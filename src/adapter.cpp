#include "adapter.h"
#include "preset.h"

#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <memory>

namespace drumform {

std::string sha256(const std::string& data) {
    uint32_t h[8], k[64];
    // The constants are the first 32 bits of the fractional parts of square and cube roots of primes.
    for (int n = 2, count = 0; count < 64; n++) {
        bool prime = true;
        for (int i = 2; i * i <= n; i++) prime &= n % i != 0;
        if (!prime) continue;
        const auto fraction = [](double v) { return (uint32_t)((v - std::floor(v)) * 4294967296.0); };
        if (count < 8) h[count] = fraction(std::sqrt((double)n));
        k[count++] = fraction(std::cbrt((double)n));
    }
    std::string s = data + '\x80';
    s.append((120 - s.size() % 64) % 64, '\0');
    for (int i = 7; i >= 0; i--) s += (char)((uint64_t)data.size() * 8 >> (8 * i));
    const auto turn = [](uint32_t v, int n) { return v >> n | v << (32 - n); };
    for (size_t at = 0; at < s.size(); at += 64) {
        uint32_t w[64], v[8];
        for (int i = 0; i < 16; i++) {
            w[i] = 0;
            for (int j = 0; j < 4; j++) w[i] = w[i] << 8 | (uint8_t)s[at + i * 4 + j];
        }
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + w[i - 7] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ w[i - 15] >> 3) +
                   (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ w[i - 2] >> 10);
        std::copy_n(h, 8, v);
        for (int i = 0; i < 64; i++) {
            const uint32_t a = v[7] + (turn(v[4], 6) ^ turn(v[4], 11) ^ turn(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const uint32_t b = (turn(v[0], 2) ^ turn(v[0], 13) ^ turn(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v, v + 7, v + 8);
            v[4] += a;
            v[0] = a + b;
        }
        for (int i = 0; i < 8; i++) h[i] += v[i];
    }
    std::string out;
    for (uint32_t v : h) for (int i = 28; i >= 0; i -= 4) out += "0123456789abcdef"[v >> i & 15];
    return out;
}

drumform_adapter read_adapter(const std::string& path) {
    const std::runtime_error wrong("This is not a Drumform fine-tune");
    const std::unique_ptr<FILE, int (*)(FILE*)> file(ggml_fopen(path.c_str(), "rb"), [](FILE* f) { return f ? std::fclose(f) : 0; });
    if (!file) throw std::runtime_error("Could not open " + path);
    std::string data(16384 + 1, '\0'); // Drumform's own limit
    data.resize(std::fread(&data[0], 1, data.size(), file.get()));
    if (data.size() < 8 || data.size() > 16384) throw wrong;
    uint64_t length = 0;
    for (int i = 7; i >= 0; i--) length = length << 8 | (uint8_t)data[i];
    if (length > data.size() - 8) throw wrong;
    Json head;
    try {
        head = parse_json(data.substr(8, (size_t)length));
    } catch (const std::exception&) {
        throw wrong;
    }
    const size_t start = 8 + (size_t)length;
    const Json* meta = head.find("__metadata__");
    const auto text = [&](const char* name) {
        const Json* v = meta ? meta->find(name) : nullptr;
        return v ? v->text : std::string();
    };
    const auto tensor = [&](const char* name, size_t count) {
        const Json* t = head.find(name);
        const Json *type = t ? t->find("dtype") : nullptr, *shape = t ? t->find("shape") : nullptr, *at = t ? t->find("data_offsets") : nullptr;
        if (!type || type->text != "F32" || !shape || shape->items.size() != 1 || shape->items[0].second.value != (double)count || !at || at->items.size() != 2) throw wrong;
        const double from = at->items[0].second.value, to = at->items[1].second.value;
        if (!(from >= 0) || to != from + 4.0 * count || to > (double)(data.size() - start) || from != std::floor(from)) throw wrong;
        VecF v(count);
        std::memcpy(v.data(), data.data() + start + (size_t)from, count * 4);
        for (float x : v) if (!std::isfinite(x)) throw wrong;
        return v;
    };
    if (head.items.size() != 3 || text("method") != "tag-style-v1") throw wrong;
    int instrument = 0;
    while (instrument < INSTRUMENTS && text("instrument") != CLASSES[instrument]) instrument++;
    if (instrument == INSTRUMENTS) throw wrong;
    return { (Instrument)instrument, text("base"), sha256(data), tensor("delta", 704), tensor("style", 64) };
}

} // namespace drumform
