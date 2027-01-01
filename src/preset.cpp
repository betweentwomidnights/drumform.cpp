#include "preset.h"

#include "engine.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace drumform {

const Json* Json::find(const char* name) const {
    for (const auto& item : items) if (item.first == name) return item.second.kind == Null ? nullptr : &item.second;
    return nullptr;
}

namespace {
constexpr size_t LARGEST = 64 * 1024; // Drumform's own limit
const char* const DETAILS[] = { "plain", "micro", "needle", "bridge", "filament", "lens" };
const char* const TAILS[] = { "fixed", "natural", "motion" };
const char* const TIMES[] = { "attack", "body", "decay" };
const char* const BANDS[] = { "bass", "low_mid", "upper_mid", "air" };

struct Parser {
    const std::string& s;
    size_t at = 0;

    [[noreturn]] static void fail() { throw std::runtime_error("Could not read the Drumform settings"); }
    void space() { while (at < s.size() && std::strchr(" \t\r\n", s[at]) && s[at]) at++; }
    bool take(char c) {
        space();
        if (at >= s.size() || s[at] != c) return false;
        at++;
        return true;
    }
    bool word(const char* w) {
        const size_t n = std::strlen(w);
        if (s.compare(at, n, w)) return false;
        at += n;
        return true;
    }
    uint32_t hex() {
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            const char c = at < s.size() ? s[at++] : 'x';
            if (c >= '0' && c <= '9') v = v * 16 + (c - '0');
            else if ((c | 32) >= 'a' && (c | 32) <= 'f') v = v * 16 + ((c | 32) - 'a' + 10);
            else fail();
        }
        return v;
    }
    std::string string() {
        std::string out;
        if (!take('"')) fail();
        while (at < s.size()) {
            const char c = s[at++];
            if (c == '"') return out;
            if (c != '\\') {
                out += c;
                continue;
            }
            const char e = at < s.size() ? s[at++] : 0;
            static const char from[] = "\"\\/bfnrt", to[] = "\"\\/\b\f\n\r\t";
            if (e == 'u') {
                uint32_t u = hex();
                if (u >= 0xD800 && u < 0xDC00 && word("\\u")) u = 0x10000 + ((u - 0xD800) << 10) + ((hex() - 0xDC00) & 0x3FF);
                if (u < 0x80) out += (char)u;
                else if (u < 0x800) out += (char)(0xC0 | u >> 6), out += (char)(0x80 | (u & 63));
                else if (u < 0x10000) out += (char)(0xE0 | u >> 12), out += (char)(0x80 | (u >> 6 & 63)), out += (char)(0x80 | (u & 63));
                else out += (char)(0xF0 | u >> 18), out += (char)(0x80 | (u >> 12 & 63)), out += (char)(0x80 | (u >> 6 & 63)), out += (char)(0x80 | (u & 63));
            } else if (const char* p = e ? std::strchr(from, e) : nullptr) out += to[p - from];
            else fail();
        }
        fail();
    }
    Json value(int depth) {
        if (depth > 32) fail();
        Json v;
        space();
        if (at >= s.size()) fail();
        const char c = s[at];
        if (c == '"') v.kind = Json::String, v.text = string();
        else if (c == '{' || c == '[') {
            at++;
            const char end = c == '{' ? '}' : ']';
            v.kind = c == '{' ? Json::Object : Json::Array;
            if (take(end)) return v;
            do {
                std::string name;
                if (c == '{') {
                    name = string();
                    if (!take(':')) fail();
                }
                v.items.emplace_back(std::move(name), value(depth + 1));
            } while (take(','));
            if (!take(end)) fail();
        } else if (word("true")) v.kind = Json::Bool, v.value = 1;
        else if (word("false")) v.kind = Json::Bool;
        else if (!word("null")) {
            const size_t start = at;
            while (at < s.size() && std::strchr("+-.eE0123456789", s[at]) && s[at]) at++;
            std::istringstream in(s.substr(start, at - start));
            in.imbue(std::locale::classic()); // hosts can change the decimal point
            v.kind = Json::Number;
            if (!(in >> v.value) || in.peek() != EOF) fail();
        }
        return v;
    }
};

double number(const Json& settings, const char* name, double fallback) {
    const Json* v = settings.find(name);
    if (!v) return fallback;
    if (v->kind != Json::Number) Parser::fail();
    return v->value;
}
bool flag(const Json& settings, const char* name, bool fallback) {
    const Json* v = settings.find(name);
    if (!v) return fallback;
    if (v->kind != Json::Bool) Parser::fail();
    return v->value != 0;
}
int64_t seed(const Json& settings, const char* name, int64_t fallback) {
    const double v = number(settings, name, (double)fallback);
    if (!(v >= -1 && v <= 2147483647) || v != (double)(int64_t)v) throw std::runtime_error("Seeds go from 0 to 2147483647");
    return (int64_t)v;
}
int choice(const Json& settings, const char* name, const char* const* names, int count) {
    const Json* v = settings.find(name);
    if (!v) return -1; // the instrument's own default
    for (int i = 0; i < count; i++) if (v->text == names[i]) return i;
    throw std::runtime_error(std::string("This preset has an unknown ") + name);
}
// Fills the values a table names, and returns them as bits.
template <class T> uint32_t table(const Json* from, const char* const* names, int count, T* to) {
    uint32_t found = 0;
    for (int i = 0; from && i < count; i++)
        if (from->find(names[i])) to[i] = (T)number(*from, names[i], 0), found |= 1u << i;
    return found;
}

// The preset's JSON from a whole file.
std::string payload(FILE* file) {
    std::string head(12, '\0');
    const auto read = [&](std::string& s) { return std::fread(&s[0], 1, s.size(), file) == s.size(); };
    const auto length = [](const std::string& s, size_t at) {
        return (uint32_t)(uint8_t)s[at] | (uint32_t)(uint8_t)s[at + 1] << 8 | (uint32_t)(uint8_t)s[at + 2] << 16 | (uint32_t)(uint8_t)s[at + 3] << 24;
    };
    if (!read(head) || head.compare(0, 4, "RIFF") || head.compare(8, 4, "WAVE")) {
        std::rewind(file);
        std::string text(LARGEST + 1, '\0');
        text.resize(std::fread(&text[0], 1, text.size(), file));
        if (text.size() > LARGEST) throw std::runtime_error("This is not a Drumform preset");
        return text;
    }
    std::string chunk(8, '\0');
    for (int i = 0; i < 256 && read(chunk); i++) {
        const uint32_t size = length(chunk, 4);
        if (!chunk.compare(0, 4, "DFRM")) {
            if (size > LARGEST) break;
            std::string text(size, '\0');
            if (!read(text)) break;
            return text;
        }
        if (size > 64u << 20 || std::fseek(file, (long)(size + size % 2), SEEK_CUR)) break;
    }
    throw std::runtime_error("This WAV has no Drumform settings in it");
}
} // namespace

Json parse_json(const std::string& text) {
    Parser p{ text };
    Json v = p.value(0);
    p.space();
    if (p.at != text.size()) Parser::fail();
    return v;
}

Preset read_preset(const std::string& path) {
    const std::unique_ptr<FILE, int (*)(FILE*)> file(ggml_fopen(path.c_str(), "rb"), std::fclose);
    if (!file) throw std::runtime_error("Could not open " + path);
    Preset p;
    p.json = parse_json(payload(file.get()));
    const Json* s = p.json.find("settings");
    if (p.json.kind != Json::Object || number(p.json, "format", 0) != 1 || !s || s->kind != Json::Object)
        throw std::runtime_error("This is not a Drumform v1 preset");
    if (const Json* model = p.json.find("model")) p.model = model->text;
    if (p.model.find('+') != std::string::npos) throw std::runtime_error("This sound needs a fine-tuned Drumform kit, which the plug-in cannot load yet");
    if (s->find("shapeSeed") || flag(*s, "linked", false)) throw std::runtime_error("This preset is from an older Drumform");

    const Json* name = s->find("instrument");
    int instrument = 0;
    while (name && instrument < INSTRUMENTS && name->text != CLASSES[instrument]) instrument++;
    if (!name || instrument == INSTRUMENTS) throw std::runtime_error("This preset has an unknown instrument");
    auto& r = p.request;
    drumform_defaults(&r, instrument);
    if (const Json* prompt = s->find("prompt")) p.prompt = prompt->text;
    r.seed = (uint32_t)std::max<int64_t>(0, seed(*s, "seed", r.seed));
    r.style_seed = seed(*s, "styleSeed", -1);
    r.amount = number(*s, "amount", r.amount);
    r.suggest = number(*s, "suggest", r.suggest);
    r.width = number(*s, "width", r.width);
    r.hz = number(*s, "hz", 0);
    r.semitones = number(*s, "semitones", 0);
    r.keep_envelope = flag(*s, "keep_envelope", false);
    r.dips = flag(*s, "dips", true);
    r.detail = choice(*s, "detail", DETAILS, 6);
    r.tail = choice(*s, "tail", TAILS, 3);
    r.held = table(s->find("knobs"), CONTROL_NAMES, CONTROLS, r.knobs);
    if (const Json* frozen = s->find("frozen")) r.frozen = 1, table(frozen, CONTROL_NAMES, CONTROLS, r.base);
    table(s->find("timing"), TIMES, 3, r.timing);
    table(s->find("tone"), BANDS, 4, r.tone);
    if (const Json* pin = s->find("pin")) {
        r.pinned = 1;
        if (table(pin->find("times"), TIMES, 3, r.pin_times) != 7 || table(pin->find("levels"), BANDS, 4, r.pin_levels) != 15) Parser::fail();
    }
    r.prompt = p.prompt.c_str();
    validate(r);
    r.prompt = nullptr;
    return p;
}

} // namespace drumform
