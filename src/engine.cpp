#include "engine.h"
#include "adapter.h"
#include "flush.h"
#include "preset.h"
#include "rng.h"
#include "text.h"

#include "ggml.h"

#include <cstdio>

namespace drumform {

static const double WIDTHS[INSTRUMENTS] = { 0.009, 0.055, 0.10, 0.065, 0.14, 0.06 };
static const char* const DETAIL_NAMES[] = { "plain", "micro", "needle", "bridge", "filament", "lens" };
static const char* const TAIL_NAMES[] = { "fixed", "natural", "motion" };
static const char* const TIME_NAMES[EDGES] = { "attack", "body", "decay" };
static const char* const TONE_NAMES[TONES] = { "bass", "low_mid", "upper_mid", "air" };
static const std::vector<Detail> DETAILS[INSTRUMENTS] = { // the default first
    { Detail::Micro, Detail::Plain, Detail::Needle },
    { Detail::Needle, Detail::Plain, Detail::Micro },
    { Detail::Needle, Detail::Plain, Detail::Micro },
    { Detail::Bridge, Detail::Filament, Detail::Lens, Detail::Plain },
    { Detail::Filament, Detail::Bridge, Detail::Lens, Detail::Plain },
    { Detail::Needle, Detail::Plain },
};

Detail detail_of(const drumform_request& r) { return r.detail < 0 ? DETAILS[r.instrument][0] : (Detail)r.detail; }
TailMode tail_of(const drumform_request& r) { return r.tail >= 0 ? (TailMode)r.tail : r.instrument == CYMBAL ? TailMode::Natural : TailMode::Fixed; }

void validate(const drumform_request& r) {
    const auto need = [](bool ok, const char* message) { if (!ok) throw std::invalid_argument(message); };
    const auto in = [](double v, double lo, double hi) { return v >= lo && v <= hi; }; // false for NaN
    need(r.size == sizeof(drumform_request), "The request does not match this version of drumform. Start from drumform_defaults.");
    need(r.instrument >= 0 && r.instrument < INSTRUMENTS, "Select an instrument");
    need(!r.prompt || decode_utf8(r.prompt).size() <= 240, "Use a prompt of up to 240 characters");
    need(r.seed <= 2147483647u && r.style_seed >= -1 && r.style_seed <= 2147483647, "Seeds go from 0 to 2147483647");
    need(in(r.amount, 0, 1.6), "Amount must be between 0 and 1.6");
    need(in(r.suggest, 0, 1), "Suggest must be between 0 and 1");
    need(r.width == 0 || in(r.width, 0.003, 0.4), "Width must be 0 for mono, or between 0.003 and 0.4");
    need(in(r.semitones, -12, 12), "Transpose by up to 12 semitones");
    need(r.hz == 0 || (r.instrument == KICK && in(r.hz, 32, 146)), "A pitch target is for kicks, between 32 and 146 Hz");
    need(r.hz == 0 || (r.semitones == 0 && !(r.held >> PITCH & 1)), "Use one of the pitch target, the pitch control and transposition");
    need(!(r.held >> WIDTH & 1) && r.held >> CONTROLS == 0, "Set the width with its own field");
    for (int i = 0; i < CONTROLS; i++) {
        need(!(r.held >> i & 1) || in(r.knobs[i], -3, 3), "Controls go from -3 to 3");
        need(!r.frozen || i == WIDTH || in(r.base[i], -3, 3), "Controls go from -3 to 3");
    }
    const auto& details = DETAILS[r.instrument];
    need(std::find(details.begin(), details.end(), detail_of(r)) != details.end(), "This instrument does not have that detail mode");
    need(r.tail <= DRUMFORM_TAIL_MOTION && (r.instrument == CYMBAL || tail_of(r) == TailMode::Fixed), "Longer tails are for cymbals");
    for (double v : r.timing) need(in(v, -50, 100), "Timing edits go from -50 to 100 percent");
    for (double v : r.tone) need(in(v, -12, 12), "Tone edits go from -12 to 12 dB");
    if (r.pinned) {
        for (double v : r.pin_times) need(in(v, 0, 15000), "Pin a rendered hit first");
        for (double v : r.pin_levels) need(in(v, -220, 220), "Pin a rendered hit first");
    }
    if (r.adapter) {
        if (r.adapter->instrument != r.instrument) throw std::invalid_argument(std::string("This fine-tune is for the ") + CLASSES[r.adapter->instrument]);
        need(r.style_seed < 0, "A fine-tune has its own timbre, so it cannot use a style seed");
    }
}

VecF body_noise(uint32_t seed) {
    VecF x((size_t)T * 52);
    const int delta[4] = { 0, 3129679, 7106111, 8844373 }, width[4] = { 30, 20, 1, 1 };
    for (int p = 0, at = 0; p < 4; at += width[p++]) {
        const VecF z = torch_randn((uint64_t)seed + delta[p], (size_t)T * width[p]);
        for (int t = 0; t < T; t++) std::copy_n(&z[(size_t)t * width[p]], width[p], &x[(size_t)t * 52 + at]);
    }
    return x;
}

Fields Engine::draw(Instrument k, uint32_t seed, const Dials& dials, const VecF& style, const VecF& offset, const VecF& shift) {
    VecF z(77, 0.0f);
    std::copy(dials.begin(), dials.end(), z.begin());
    if (!style.empty()) {
        z[12] = 1;
        std::copy(style.begin(), style.end(), z.begin() + 13);
    }
    const VecF x = nets.body(k, body_noise(seed), z, offset, shift);
    const float* table = &nets.array("body.table").f[(size_t)k * 2 * T * 50]; // center, scale
    const float* curve = &nets.array("scales.curve").f[(size_t)k * 2 * T];
    Fields f((size_t)T * FIELDS);
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < 50; c++) f[t * FIELDS + c] = x[t * 52 + c] * table[(T + t) * 50 + c] + table[t * 50 + c];
        f[t * FIELDS + 50] = x[t * 52 + 51] * curve[T + t] + curve[t];
    }
    return f;
}

template <class C> static void append(std::string& key, const C& values) {
    key.append((const char*)values.data(), values.size() * sizeof(values[0]));
    key += '|';
}
static void append(std::string& key, std::initializer_list<double> values) { append(key, Vec(values)); }

// Runs it again on the CPU when the GPU turns out to lack an operation.
template <class F> static auto anywhere(Nets& nets, const F& run) {
    const FlushTiny mode;
    try {
        return run();
    } catch (const Unsupported&) {
        if (!nets.fall_back()) throw;
    }
    return run();
}

static Request request_of(const drumform_request& r) {
    Request q;
    q.instrument = (Instrument)r.instrument;
    q.prompt = r.prompt ? r.prompt : "";
    q.seed = r.seed;
    q.amount = r.amount;
    q.suggest = r.suggest;
    q.hz = r.hz;
    q.frozen = r.frozen != 0;
    for (int i = 0; i < CONTROLS; i++) q.held[i] = r.held >> i & 1, q.knobs[i] = r.knobs[i], q.base[i] = r.base[i];
    return q;
}

void Engine::check(const drumform_request& r) const {
    validate(r);
    if (r.adapter && r.adapter->base != nets.digest()) throw std::invalid_argument("This fine-tune was made for other Drumform weights");
}

Plan Engine::plan(const drumform_request& r) {
    check(r);
    return anywhere(nets, [&] { return reader.plan(request_of(r)); });
}
Hit Engine::render(const drumform_request& r) {
    check(r);
    return anywhere(nets, [&] { return attempt(r); });
}

Hit Engine::attempt(const drumform_request& r) {
    const Instrument k = (Instrument)r.instrument;
    Hit hit;
    hit.plan = reader.plan(request_of(r));
    const Plan& p = hit.plan;

    VecF style, offset = p.offset;
    if (r.adapter) {
        style = r.adapter->style;
        if (std::any_of(p.shift.begin(), p.shift.end(), [](float v) { return v != 0; }))
            for (int i = 0; i < 64; i++) style[i] = (float)clamp(style[i] + p.shift[i], -3, 3);
        offset.resize(704);
        for (int i = 0; i < 704; i++) offset[i] += r.adapter->delta[i]; // the network adds this to the instrument's embedding
    } else if (r.style_seed >= 0) {
        NumpyRng rng({ 3628437, (uint64_t)r.style_seed, 20000013 });
        VecF noise(64);
        for (auto& v : noise) v = rng.normal_f();
        style = nets.style(k, std::move(noise), VecF(p.z.begin(), p.z.end()));
        for (int i = 0; i < 64; i++) style[i] = (float)clamp(style[i] + p.shift[i], -3, 3);
    }
    const Detail detail = detail_of(r);
    const TailMode tail = tail_of(r);
    std::string key;
    append(key, { (double)k, (double)r.seed, (double)detail, r.dips && k == CYMBAL ? 1.0 : 0.0 });
    append(key, style);
    append(key, p.z);
    append(key, offset);
    append(key, p.shift);
    Cache& c = caches_[k];
    if (key != c.body_key) {
        c.body_key.clear(); // stays empty if this throws
        c.finish_key.clear();
        const Fields f = draw(k, r.seed, p.z, style, offset, p.shift);
        c.mono = decode(nets, k, r.seed, f, detail, r.dips != 0);
        c.body_key = key;
    }
    key.clear();
    append(key, { p.strength, r.width, r.hz, (double)tail });
    if (p.strength) for (const auto& m : p.color) append(key, m);
    if (key != c.finish_key) {
        c.finish_key.clear();
        c.sculptor = std::make_shared<Sculptor>(finish(nets, colorize(c.mono, p), k, r.seed, r.width, r.hz, tail, c.pitch));
        c.finish_key = key;
    }
    hit.pitch = c.pitch;
    hit.sculptor = c.sculptor;
    edit(hit, r);
    return hit;
}

void edit(Hit& hit, const drumform_request& r) {
    const FlushTiny mode;
    const Audio& wave = hit.sculptor->hit();
    hit.times = hit.sculptor->times;
    hit.levels = hit.sculptor->levels;
    hit.limited.clear();
    bool timing = false, tone = false;
    for (double v : r.timing) timing |= v != 0;
    for (double v : r.tone) tone |= v != 0;
    Audio source;
    if (r.pinned || timing || tone) {
        Edits e;
        const double last = (double)(wave[0].size() - 1 - PREROLL) * 1000 / RATE;
        double before = 0;
        for (int i = 0; i < EDGES && (r.pinned || timing); i++) {
            const double want = (r.pinned ? r.pin_times[i] : hit.times[i]) * (1 + r.timing[i] / 100);
            e.times[i] = before = std::max(before, std::min(last, want));
            if (before != want) hit.limited.push_back(TIME_NAMES[i]);
        }
        e.absolute = r.pinned != 0;
        for (int i = 0; i < TONES; i++) e.tone[i] = r.tone[i], e.levels[i] = r.pin_levels[i] + r.tone[i];
        Limits limits;
        source = hit.sculptor->render(e, limits);
        const double top = peak(source);
        const double g = std::min(1.5, 0.8 / std::max(1e-12, top));
        if (source != wave) for (auto& channel : source) for (auto& v : channel) v *= g;
        if (limits.envelope) hit.limited.push_back("envelope");
        for (int i = 0; i < TONES; i++)
            if (limits.filter[i] || limits.clipped[i]) hit.limited.push_back(TONE_NAMES[i]);
    } else {
        source = wave;
    }
    hit.audio = transpose(source, r.semitones, r.keep_envelope != 0);
    if (!(peak(hit.audio) <= 1)) throw std::runtime_error("The render is out of range");
}

// ---- presets -----------------------------------------------------------------------------------

static std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        char hex[8];
        if (c == '"' || c == '\\') out += '\\', out += (char)c;
        else if (c < 0x20) std::snprintf(hex, sizeof hex, "\\u%04x", c), out += hex;
        else out += (char)c;
    }
    return out + "\"";
}
static std::string number(double v) {
    char s[32] = "";
    std::snprintf(s, sizeof s, "%.17g", v);
    std::replace(s, s + sizeof s, ',', '.'); // hosts can change the decimal point
    return s;
}
template <class V> static std::string table(const char* const* names, int n, const V& values, uint32_t which) {
    std::string out;
    for (int i = 0; i < n; i++) if (which >> i & 1) out += (out.empty() ? "" : ",") + quoted(names[i]) + ":" + number(values[i]);
    return "{" + out + "}";
}

std::string preset_json(const drumform_request& r, const Plan& p, const std::string& model) {
    constexpr uint32_t ALL = (1u << CONTROLS) - 1 - (1u << WIDTH);
    uint32_t timing = 0, tone = 0;
    for (int i = 0; i < EDGES; i++) timing |= (r.timing[i] != 0) << i;
    for (int i = 0; i < TONES; i++) tone |= (r.tone[i] != 0) << i;
    Vec frozen(r.base, r.base + CONTROLS), knobs(r.knobs, r.knobs + CONTROLS);
    for (int i = 0; i < EDGES; i++) (r.held >> i & 1 ? knobs : frozen)[i] = p.z[i]; // as they were fitted together
    const auto flag = [](bool v) { return v ? "true" : "false"; };
    std::string s = "{\"format\":1,\"version\":\"1.0.0\",\"model\":" + quoted(model) + ",\"settings\":{\"instrument\":" + quoted(CLASSES[r.instrument]);
    s += ",\"prompt\":" + quoted(r.prompt ? r.prompt : "") + ",\"seed\":" + std::to_string(r.seed);
    s += ",\"styleSeed\":" + (r.style_seed < 0 ? "null" : std::to_string(r.style_seed));
    s += ",\"amount\":" + number(r.amount) + ",\"suggest\":" + number(r.suggest) + ",\"width\":" + number(r.width);
    s += ",\"hz\":" + (r.hz > 0 ? number(r.hz) : "null") + ",\"semitones\":" + number(r.semitones);
    s += std::string(",\"keep_envelope\":") + flag(r.keep_envelope) + ",\"detail\":" + quoted(DETAIL_NAMES[(int)detail_of(r)]);
    s += ",\"tail\":" + quoted(TAIL_NAMES[(int)tail_of(r)]) + ",\"dips\":" + flag(r.dips) + ",\"knobs\":" + table(CONTROL_NAMES, CONTROLS, knobs, r.held);
    s += ",\"frozen\":" + (r.frozen ? table(CONTROL_NAMES, CONTROLS, frozen, ALL) : "null");
    s += ",\"timing\":" + table(TIME_NAMES, EDGES, r.timing, timing) + ",\"tone\":" + table(TONE_NAMES, TONES, r.tone, tone) + ",\"pin\":";
    if (r.pinned) s += "{\"times\":" + table(TIME_NAMES, EDGES, r.pin_times, 7) + ",\"levels\":" + table(TONE_NAMES, TONES, r.pin_levels, 15) + "}";
    else s += "null";
    return s + "},\"controls\":" + table(CONTROL_NAMES, CONTROLS, p.z, ALL) + "}";
}

} // namespace drumform

// ---- C API -------------------------------------------------------------------------------------

using namespace drumform;

struct drumform_engine { Engine engine; };

namespace {
struct Result : drumform_hit {
    Hit made;
    VecF samples;
    std::string text[5], digest;
};
drumform_hit* result(Hit hit, const drumform_request& r, const std::string& digest, int64_t start) {
    auto out = std::make_unique<Result>();
    const int channels = (int)hit.audio.size(), frames = channels ? (int)hit.audio[0].size() : 0; // a plan has none
    out->samples.resize((size_t)channels * frames);
    for (int c = 0; c < channels; c++)
        for (int i = 0; i < frames; i++) out->samples[(size_t)i * channels + c] = (float)hit.audio[c][i];
    const auto joined = [](const std::vector<std::string>& v, const char* by) {
        std::string s;
        for (size_t i = 0; i < v.size(); i++) s += (i ? by : "") + v[i];
        return s;
    };
    out->text[0] = joined(hit.plan.cues, ", ");
    out->text[1] = joined(hit.plan.unmatched, ", ");
    out->text[2] = joined(hit.plan.notes, "\n");
    out->text[3] = joined(hit.limited, ", ");
    out->text[4] = preset_json(r, hit.plan, digest);
    out->digest = digest;
    out->frames = frames;
    out->channels = channels;
    out->audio = out->samples.data();
    std::copy(hit.plan.z.begin(), hit.plan.z.end(), out->controls);
    std::copy(hit.plan.proposal.begin(), hit.plan.proposal.end(), out->proposed);
    std::copy(hit.times.begin(), hit.times.end(), out->times);
    std::copy(hit.levels.begin(), hit.levels.end(), out->levels);
    out->output_hz = hit.pitch.output;
    out->cues = out->text[0].c_str();
    out->unmatched = out->text[1].c_str();
    out->notes = out->text[2].c_str();
    out->limited = out->text[3].c_str();
    out->preset = out->text[4].c_str();
    out->made = std::move(hit);
    out->seconds = (double)(ggml_time_us() - start) * 1e-6;
    return out.release();
}
void report(char* error, size_t size, const char* message) {
    if (error && size) std::snprintf(error, size, "%s", message);
}
} // namespace

int drumform_api_version(void) { return DRUMFORM_API_VERSION; }
const char* drumform_version(void) { return DRUMFORM_VERSION; }
const char* drumform_instrument_name(int i) { return i >= 0 && i < INSTRUMENTS ? CLASSES[i] : nullptr; }
const char* drumform_control_name(int i) { return i >= 0 && i < CONTROLS ? CONTROL_NAMES[i] : nullptr; }

drumform_engine* drumform_open(const char* model, const char* device, int threads, char* error, size_t size) {
    try {
        return new drumform_engine{ { model ? model : "", device ? device : "", threads } };
    } catch (const std::exception& e) {
        report(error, size, e.what());
        return nullptr;
    }
}
void drumform_close(drumform_engine* e) { delete e; }
int drumform_control_scale(const drumform_engine* e, int instrument, int control, double* center, double* scale) {
    if (instrument < 0 || instrument >= INSTRUMENTS || control < 0 || control >= CONTROLS) return 1;
    *center = e->engine.reader.center((Instrument)instrument, control);
    *scale = e->engine.reader.scale((Instrument)instrument, control);
    return 0;
}
const char* drumform_backend(const drumform_engine* e) { return e->engine.nets.backend().c_str(); }

drumform_adapter* drumform_adapter_open(const char* path, char* error, size_t size) {
    try {
        return new drumform_adapter(read_adapter(path ? path : ""));
    } catch (const std::exception& e) {
        report(error, size, e.what());
        return nullptr;
    }
}
void drumform_adapter_close(drumform_adapter* a) { delete a; }
int drumform_adapter_instrument(const drumform_adapter* a) { return a->instrument; }
const char* drumform_adapter_id(const drumform_adapter* a) { return a->id.c_str(); }

void drumform_defaults(drumform_request* r, int instrument) {
    *r = {};
    r->size = sizeof *r;
    r->instrument = instrument;
    r->seed = 1090;
    r->style_seed = -1;
    r->amount = 1;
    r->suggest = 0.65;
    r->width = instrument >= 0 && instrument < INSTRUMENTS ? WIDTHS[instrument] : 0;
    r->detail = DRUMFORM_DETAIL_AUTO;
    r->tail = DRUMFORM_TAIL_AUTO;
    r->dips = 1;
}

void drumform_starter(drumform_request* r, int instrument) {
    static const struct { const char* prompt; uint32_t seed; double suggest; } starts[INSTRUMENTS] = {
        { "techno, heavy, Playboi Carti", 8042901, 0.65 },       { "an old Motown recording", 5794179, 0.65 },
        { "electronic clap in a house tune", 2359148, 0.95 },    { "closed hat with a woody stick tip", 9062140, 0.85 },
        { "defined ride ping over a smooth wash", 3086121, 0.95 }, { "conga", 2389201, 0.95 },
    };
    drumform_defaults(r, instrument);
    if (instrument < 0 || instrument >= INSTRUMENTS) return;
    r->prompt = starts[instrument].prompt;
    r->seed = starts[instrument].seed;
    r->suggest = starts[instrument].suggest;
}

// The model that a preset names.
static std::string digest_of(const drumform_engine* e, const drumform_request* r) {
    const std::string& base = e->engine.nets.digest();
    return r->adapter ? base + "+" + r->adapter->id : base;
}
drumform_hit* drumform_plan(drumform_engine* e, const drumform_request* r, char* error, size_t size) {
    try {
        const int64_t start = ggml_time_us();
        e->engine.nets.cancelled = nullptr;
        Hit hit;
        hit.plan = e->engine.plan(*r);
        return result(std::move(hit), *r, digest_of(e, r), start);
    } catch (const std::exception& x) {
        report(error, size, x.what());
        return nullptr;
    }
}
drumform_hit* drumform_render(drumform_engine* e, const drumform_request* r, drumform_cancel cancel, void* user, char* error, size_t size) {
    try {
        const int64_t start = ggml_time_us();
        e->engine.nets.cancelled = cancel ? std::function<bool()>([=] { return cancel(user) != 0; }) : nullptr;
        return result(e->engine.render(*r), *r, digest_of(e, r), start);
    } catch (const std::exception& x) {
        report(error, size, x.what());
        return nullptr;
    }
}
drumform_hit* drumform_refinish(const drumform_hit* hit, const drumform_request* r, char* error, size_t size) {
    try {
        const int64_t start = ggml_time_us();
        const Result& from = static_cast<const Result&>(*hit);
        validate(*r);
        if (!from.made.sculptor) throw std::invalid_argument("A plan has no sound. Render it first.");
        Hit made;
        made.plan = from.made.plan;
        made.pitch = from.made.pitch;
        made.sculptor = from.made.sculptor;
        edit(made, *r);
        return result(std::move(made), *r, from.digest, start);
    } catch (const std::exception& x) {
        report(error, size, x.what());
        return nullptr;
    }
}
void drumform_hit_free(drumform_hit* hit) { delete static_cast<Result*>(hit); }

void drumform::write_wav(const std::string& path, const drumform_hit& hit, const std::string& preset) {
    const Result& r = static_cast<const Result&>(hit);
    if (!r.frames) throw std::invalid_argument("A plan has no sound. Render it first.");
    std::string data, head;
    const auto put = [](std::string& s, uint32_t v, int bytes) { for (int i = 0; i < bytes; i++) s += (char)(v >> (8 * i)); };
    for (int i = 0; i < r.frames; i++)
        for (const auto& c : r.made.audio) put(data, (uint32_t)(int32_t)std::nearbyint(c[i] * 8388607.0), 3);
    const uint32_t length = (uint32_t)data.size();
    if (length % 2) data += '\0';
    std::string extra = "DFRM";
    put(extra, (uint32_t)preset.size(), 4);
    extra += preset;
    if (extra.size() % 2) extra += '\0';
    head = "RIFF";
    put(head, (uint32_t)(36 + data.size() + extra.size()), 4);
    head += "WAVEfmt ";
    put(head, 16, 4);
    put(head, 1, 2);
    put(head, (uint32_t)r.channels, 2);
    put(head, RATE, 4);
    put(head, (uint32_t)(RATE * 3 * r.channels), 4);
    put(head, (uint32_t)(3 * r.channels), 2);
    put(head, 24, 2);
    head += "data";
    put(head, length, 4);
    FILE* f = ggml_fopen(path.c_str(), "wb");
    bool ok = f != nullptr;
    for (const std::string* s : { &head, &data, &extra }) ok = ok && std::fwrite(s->data(), 1, s->size(), f) == s->size();
    if (f) ok = std::fclose(f) == 0 && ok;
    if (!ok) throw std::runtime_error("Could not write " + path);
}
int drumform_write_wav(const char* path, const drumform_hit* hit, char* error, size_t size) {
    try {
        write_wav(path, *hit, hit->preset);
        return 0;
    } catch (const std::exception& x) {
        report(error, size, x.what());
        return 1;
    }
}
