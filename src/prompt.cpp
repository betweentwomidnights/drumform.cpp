#include "prompt.h"
#include "rng.h"
#include "signal.h"
#include "text.h"
#include "words_generated.h"

#include <cstdlib>
#include <iterator>
#include <set>
#include <sstream>

namespace drumform {

const char* const CONTROL_NAMES[CONTROLS] = { "attack", "body", "decay", "width", "bass", "low_mid", "upper_mid", "air", "ring", "pitch", "resonance", "crest" };
static const int COLUMNS[11] = { 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11 };
static const int LATENT = 32, TEXT = 1273, CUT = 1241, SCENES = (int)std::size(words::scenes), HINT = INSTRUMENTS;
static const double JOINT = 3.7, LEARNED = 3.4, COLOR = 1.25;
static const double LAST_MS = (N - 1024 - PREROLL) * 1000.0 / RATE, LAST = std::log2(LAST_MS);
static const double LONGEST = std::log2((FRAMES - PREROLL - 1) * 1000.0 / RATE);

// Row `i` of a tensor's first axis.
struct Rows {
    const HostArray& a;
    size_t at, stride;
    Rows(const HostArray& a, size_t i) : a(a), at(0), stride(a.size() / a.shape[0]) { at = i * stride; }
    double operator[](size_t i) const { return a[at + i]; }
};

static Vec times(const Vec& x, const Rows& m, size_t cols) { // x @ m
    Vec y(cols, 0.0);
    for (size_t i = 0; i < x.size(); i++)
        if (x[i]) for (size_t j = 0; j < cols; j++) y[j] += x[i] * m[i * cols + j];
    return y;
}
static double magnitude(const Vec& x, const Rows& metric) {
    return std::sqrt(std::max(0.0, dot(times(x, metric, x.size()), x)));
}
static Vec limit(Vec x, const Rows& metric, double radius) {
    const double g = std::min(1.0, radius / std::max(magnitude(x, metric), 1e-7));
    for (auto& v : x) v *= g;
    return x;
}

Reader::Reader(Nets& nets) : nets_(nets), books_(HINT + 1) {
    for (size_t i = 0; i < nets.array("scales.center").size(); i++) {
        center_.push_back(nets.array("scales.center")[i]);
        scale_.push_back(nets.array("scales.scale")[i]);
    }
    const auto index = [&](const char* key, std::map<std::string, int>& out) {
        const auto& list = nets.strings(key);
        for (size_t i = 0; i < list.size(); i++) out[list[i]] = (int)i;
    };
    index("profiles", profiles_);
    index("words", words_);
    index("tokens", tokens_);
    for (size_t i = 0; i < std::size(words::terms); i++)
        for (int b = 0; b <= HINT; b++) if (words::terms[i].books >> b & 1) books_[b][words::terms[i].phrase] = (int)i;
}

// ---- language.py: known phrases ----------------------------------------------------------------

static std::vector<std::pair<std::string, double>> mix(const std::string& text) {
    std::istringstream in(text);
    std::vector<std::pair<std::string, double>> out;
    for (std::string label, weight; in >> label >> weight;) {
        std::replace(label.begin(), label.end(), '_', ' ');
        out.emplace_back(label, std::strtod(weight.c_str(), nullptr));
    }
    return out;
}

std::vector<Reader::Cue> Reader::parse(int book, const std::string& text, std::vector<std::string>* rest) const {
    const auto w = prompt_tokens(decode_utf8(text));
    std::vector<Cue> cues, out;
    std::vector<std::string> other;
    double gain = 1;
    for (size_t i = 0; i < w.size();) {
        int found = -1;
        size_t n = std::min<size_t>(6, w.size() - i);
        for (; n > 0; n--) {
            std::string phrase = w[i];
            for (size_t j = 1; j < n; j++) phrase += " " + w[i + j];
            const auto it = books_[book].find(phrase);
            if (it != books_[book].end()) { found = it->second; break; }
        }
        if (found >= 0) {
            const auto& t = words::terms[found];
            if (t.kind != words::Instrument) {
                cues.push_back({ t.phrase, t.name, t.kind, gain, mix(t.mix) });
                gain = 1;
            }
            i += n;
            continue;
        }
        const std::string& word = w[i++];
        const auto g = std::find_if(std::begin(words::gains), std::end(words::gains), [&](const words::Gain& g) { return word == g.word; });
        if (g != std::end(words::gains)) gain = clamp(gain * g->gain, -1.75, 1.75);
        else if (word == "but" || (word.size() == 1 && std::string(",;/+.!?").find(word) != std::string::npos)) gain = 1;
        else if (std::find(std::begin(words::ignore), std::end(words::ignore), word) == std::end(words::ignore)) other.push_back(word), gain = 1;
    }
    for (const auto& c : cues) { // one of each meaning, the strongest. Opposites stay and cancel.
        const auto it = std::find_if(out.begin(), out.end(), [&](const Cue& o) { return o.links == c.links && (o.amount < 0) == (c.amount < 0); });
        if (it == out.end()) out.push_back(c);
        else if (std::fabs(c.amount) > std::fabs(it->amount)) *it = c;
    }
    if (rest) *rest = other;
    return out;
}

// ---- style.py: phrases to directions -----------------------------------------------------------

int Reader::profile(int k, const std::string& label) const { // -1 without support on this instrument
    const size_t slash = label.find('/');
    const std::string family = label.substr(0, slash), name = label.substr(slash + 1);
    std::vector<std::string> tries = { label };
    if (family == "machine") {
        if (name == "tr 808" || name == "tr 909") tries.push_back("scene/" + name.substr(3));
        tries.push_back("scene/drum machine");
    } else if (family == "scene") {
        for (const auto& p : words::parents) if (name == p.from) tries.push_back(std::string("scene/") + p.to);
    }
    for (const auto& t : tries) {
        const auto it = profiles_.find(t);
        if (it != profiles_.end() && Rows(nets_.array("cond.trust"), k)[it->second] > 0) return it->second;
    }
    return -1;
}

Reader::Direction Reader::bounded(int k, Vec q, double radius) const {
    const Rows metric(nets_.array("cond.metric"), k), shape(nets_.array("cond.shape"), k);
    Direction d;
    d.timbre = times(q, Rows(nets_.array("cond.timbre"), k), 64);
    d.dials = limit(times(q, Rows(nets_.array("cond.knobs"), k), 11), shape, radius);
    d.timbre = limit(d.timbre, metric, radius);
    d.distance = magnitude(d.timbre, metric);
    d.q = std::move(q);
    return d;
}

Reader::Direction Reader::direction(int k, const std::vector<Cue>& cues, Plan& info, std::vector<Cue>& used, std::vector<std::string>& extra) const {
    const Rows trust(nets_.array("cond.trust"), k);
    const auto& names = nets_.strings("profiles");
    const auto note = [&](const std::string& s) { if (std::find(info.notes.begin(), info.notes.end(), s) == info.notes.end()) info.notes.push_back(s); };
    Vec q(profiles_.size(), 0.0);
    double strongest = 1;
    for (const auto& cue : cues) {
        auto links = cue.links;
        const size_t given = links.size();
        std::istringstream parts(cue.name);
        for (std::string part; std::getline(parts, part, ',');) { // listener judgments of the same word
            if (!part.empty() && part[0] == ' ') part.erase(0, 1);
            for (const auto& hint : words::by_ear) {
                if (part != hint.from) continue;
                for (const auto& [tag, weight] : mix(hint.to)) {
                    const std::string label = "judged/" + tag;
                    const auto it = profiles_.find(label);
                    if (it == profiles_.end() || !(trust[it->second] > 0)) continue;
                    const auto old = std::find_if(links.begin() + given, links.end(), [&](const auto& l) { return l.first == label; });
                    if (old == links.end()) links.emplace_back(label, weight);
                    else if (std::fabs(weight) >= std::fabs(old->second)) old->second = weight;
                }
            }
        }
        Vec u(q.size(), 0.0);
        double length = 0;
        bool any = false;
        for (const auto& [label, weight] : links) {
            length += weight * weight;
            const int i = profile(k, label);
            if (i < 0) {
                note("No support for " + label.substr(label.find('/') + 1) + " on " + CLASSES[k]);
                continue;
            }
            if (names[i] != label) note(label + " approximated by " + names[i]);
            u[i] += weight * trust[i];
        }
        for (double v : u) any |= v != 0;
        if (!any) {
            extra.push_back(cue.term);
            continue;
        }
        if (cue.kind == words::Association) note(cue.term + " interpreted as " + cue.name);
        for (size_t i = 0; i < q.size(); i++) q[i] += u[i] * cue.amount / std::max(std::sqrt(length), 1e-6);
        strongest = std::max(strongest, std::fabs(cue.amount));
        used.push_back(cue);
    }
    if (!used.empty()) for (auto& v : q) v /= std::sqrt((double)used.size());
    Direction d = bounded(k, std::move(q), strongest);
    for (const auto& c : used) d.family |= c.kind == words::Family;
    if (!used.empty() && d.distance < 1e-6) note("Opposing style cues canceled");
    return d;
}

Vec Reader::moves(int k, const Dials& base, const Direction& d) const { // Patch.delta
    const Rows table(nets_.array("cond.moves"), k); // profile, sign, 1 + controls, controls
    double total = 0;
    for (double v : d.q) total += std::fabs(v);
    if (!total) return d.dials;
    Vec out(11, 0.0);
    for (size_t i = 0; i < d.q.size(); i++) {
        const double w = std::fabs(d.q[i]) / std::max(1.0, total);
        const size_t at = (i * 2 + (d.q[i] < 0)) * 12 * 11;
        if (w) for (int r = 0; r < 12; r++)
            for (int c = 0; c < 11; c++) out[c] += w * (r ? base[COLUMNS[r - 1]] : 1.0) * table[at + r * 11 + c];
    }
    return limit(std::move(out), Rows(nets_.array("cond.shape"), k), 3.4);
}

static bool ordered(const double* t) { // prior.compatible
    return t[1] - t[0] >= -1e-6 && t[2] - t[1] >= -1e-6 && t[0] >= -1e-6 && t[2] <= LONGEST + 1e-6;
}

void Reader::order_times(Dials& z, const Dials& fixed, int k, double lower, double upper) const {
    double raw[3], lo[3], hi[3], cap[3];
    bool bad = false;
    for (int i = 0; i < 3; i++) {
        const double m = center_[k * CONTROLS + i], s = scale_[k * CONTROLS + i];
        raw[i] = m + z[i] * s;
        bad |= raw[i] < lower || raw[i] > upper || (i && raw[i] <= raw[i - 1]);
        // A small offset keeps the order strict after rounding.
        lo[i] = (fixed[i] ? raw[i] : std::max(m - 3 * s, lower + 1e-5)) - i * 0.01;
        hi[i] = (fixed[i] ? raw[i] : std::min(m + 3 * s, upper - 1e-5)) - i * 0.01;
    }
    for (int i = 2; i >= 0; i--) cap[i] = i < 2 ? std::min(hi[i], cap[i + 1]) : hi[i];
    if (!bad || lo[0] > cap[0] || lo[1] > cap[1] || lo[2] > cap[2]) return;
    double last = -1e300;
    for (int i = 0; i < 3; i++) {
        last = std::max(last, std::min(std::max(raw[i] - i * 0.01, lo[i]), cap[i]));
        if (!fixed[i]) z[i] = (float)clamp((last + i * 0.01 - center_[k * CONTROLS + i]) / scale_[k * CONTROLS + i], -3, 3);
    }
}

Dials Reader::suggest(const Dials& base, const Vec& offset, int k, double strength, const Dials& locked) const {
    if (!strength) return base;
    Dials z = base;
    for (int i = 0; i < 11; i++)
        if (!locked[COLUMNS[i]]) z[COLUMNS[i]] = (float)clamp(base[COLUMNS[i]] + strength * offset[i], -3, 3);
    order_times(z, locked, k, 0, LAST);
    double t[3];
    for (int i = 0; i < 3; i++) t[i] = center_[k * CONTROLS + i] + scale_[k * CONTROLS + i] * z[i];
    if (!ordered(t) || t[2] > LAST) std::copy_n(base.begin(), 3, z.begin());
    return z;
}

static size_t map_size(int i) { static const size_t n[3] = { 13 * 16, 10 * 20, 7 * 25 }; return 2 * n[i]; }

Reader::Mix Reader::combine(int k, const Direction& d, const Dials& base, double patch, const Dials& locked) const {
    Mix m;
    Vec code = times(d.q, Rows(nets_.array("cond.latent"), k), LATENT);
    const double g = LEARNED / std::max(1.0, norm(code) / std::max(1.0, d.distance));
    const Vec offset = times(code, Rows(nets_.array("cond.weights"), k), 704);
    for (double v : offset) m.offset.push_back((float)(v * g));
    for (double v : d.timbre) m.shift.push_back((float)(v * JOINT));
    Vec step = moves(k, base, d);
    for (int i = 0; i < 11; i++) step[i] = d.family ? 0.9 * step[i] + 0.4 * d.dials[i] : 0.63 * step[i] + 0.64 * d.dials[i];
    m.z = suggest(base, step, k, patch, locked);
    for (int i = 0; i < 3; i++) m.color[i] = times(d.q, Rows(nets_.array("cond.effect." + std::to_string(i)), k), map_size(i));
    return m;
}

// "Not clicky" has no opposite of its own on kicks and percussion. Use soft, smooth and clean.
Reader::Mix Reader::anchored(int k, const Direction& d, const std::vector<Cue>& used, const Dials& base, double patch, const Dials& locked, Plan& info) const {
    Mix old = combine(k, d, base, patch, locked);
    const int clicky = profiles_.at("trait/clicky");
    const double trust = Rows(nets_.array("cond.trust"), k)[clicky];
    double radius = 1;
    bool named = false;
    for (const auto& c : used) {
        named |= c.name == "pillowy" || c.name == "clicky";
        radius = std::max(radius, std::fabs(c.amount));
    }
    if ((k != KICK && k != PERC) || !named || d.q[clicky] >= -1e-7 || trust <= 0) return old;
    Plan ignored;
    std::vector<Cue> cues;
    std::vector<std::string> extra;
    const Direction alt = direction(k, parse(k, "soft smooth clean", nullptr), ignored, cues, extra);
    Vec q = d.q;
    q[clicky] = 0;
    for (size_t i = 0; i < q.size(); i++) q[i] -= d.q[clicky] / trust * alt.q[i];
    Direction fixed = bounded(k, std::move(q), radius);
    fixed.family = d.family;
    Mix m = combine(k, fixed, base, patch, locked);
    for (int i = 0; i < CONTROLS; i++) m.z[i] = (float)(old.z[i] * 0.7 + m.z[i] * 0.3);
    info.notes.push_back("Uses the independent soft, smooth and clean timbre profiles.");
    return m;
}

// ---- sentence.py: the whole phrase -------------------------------------------------------------

static bool is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2CEAF) ||
           (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

VecF Reader::encode(const std::string& line) const { // mean word-piece vector, or zeros if any is unknown
    const HostArray& table = nets_.array("potion.embeddings");
    const size_t dim = table.shape[1];
    std::vector<Text> split(1);
    for (uint32_t c : decode_utf8(line)) { // BertPreTokenizer: spaces, punctuation and single CJK characters
        const bool alone = c == '\'' || is_cjk(c);
        if (c == ' ' || alone) split.emplace_back();
        if (c != ' ') split.back().push_back(c);
        if (alone) split.emplace_back();
    }
    std::vector<int> ids;
    for (const auto& w : split) {
        if (w.size() > 100) return VecF(dim, 0.0f);
        for (size_t i = 0; i < w.size();) {
            size_t n = w.size() - i;
            for (; n > 0; n--) {
                const auto it = tokens_.find((i ? "##" : "") + encode_utf8(&w[i], n));
                if (it != tokens_.end()) { ids.push_back(it->second); break; }
            }
            if (!n) return VecF(dim, 0.0f);
            i += n;
        }
    }
    Vec sum(dim, 0.0);
    for (int id : ids) for (size_t j = 0; j < dim; j++) sum[j] += table.f[id * dim + j];
    VecF out(dim);
    for (size_t j = 0; j < dim; j++) out[j] = ids.empty() ? 0.0f : (float)(sum[j] / (double)ids.size());
    return out;
}

static double length(const VecF& v) {
    double s = 0;
    for (float x : v) s += (double)x * x;
    return std::sqrt(s);
}

bool Reader::embed(const std::string& line, VecF& v) const {
    if (line.empty()) return false;
    v = encode(line);
    if (length(v) < 1e-6) { // one odd word should not lose the rest
        std::istringstream in(line);
        int n = 0;
        for (std::string word; in >> word; n++) {
            const VecF one = encode(word);
            for (size_t i = 0; i < v.size(); i++) v[i] += one[i];
        }
        for (auto& x : v) x = n > 1 ? x / n : 0;
    }
    const double scale = std::max(length(v), 1e-8);
    bool any = false;
    for (auto& x : v) any |= (x = (float)(x / scale)) != 0;
    return any;
}

bool Reader::project(int k, const std::string& text, Vec& out) const {
    const std::string line = plain(decode_utf8(text));
    VecF x;
    if (!embed(line, x)) return false;
    const auto apply = [&](const std::string& key, const Vec& v) {
        const Rows center(nets_.array("cond." + key + ".center"), k);
        Vec d(v.size());
        for (size_t i = 0; i < d.size(); i++) d[i] = v[i] - center[i];
        return times(d, Rows(nets_.array("cond." + key + ".matrix"), k), TEXT);
    };
    out = apply("base", Vec(x.begin(), x.end()));
    std::set<int> known;
    std::istringstream in(line);
    for (std::string word; in >> word;) {
        const auto it = words_.find(word);
        if (it != words_.end()) known.insert(it->second);
    }
    if (known.empty()) return true;
    Vec w(words_.size(), 0.0);
    for (int i : known) w[i] = 1 / std::sqrt((double)known.size());
    const Vec b = apply("terms", w);
    for (int i = 0; i < TEXT; i++) out[i] = 0.65 * out[i] + 0.35 * b[i];
    return true;
}

Reader::Parts Reader::separate(int k, const Vec& v) const {
    Parts p;
    const Rows least(nets_.array("cond.minimum"), k);
    p.z.assign(v.begin(), v.begin() + 11);
    p.r.assign(v.begin() + 11, v.begin() + 75);
    p.c.assign(v.begin() + CUT, v.end());
    const double dz = std::max(least[0] * 0.82, magnitude(p.z, Rows(nets_.array("cond.shape"), k)));
    const double dr = std::max(least[1] * 0.82, magnitude(p.r, Rows(nets_.array("cond.metric"), k)));
    const double dc = std::max(least[2] * 0.82, norm(p.c));
    for (auto& x : p.z) x /= dz;
    for (auto& x : p.r) x /= dr;
    for (auto& x : p.c) x /= dc;
    size_t at = 75;
    for (int i = 0; i < 3; i++) {
        p.maps[i].assign(v.begin() + at, v.begin() + at + map_size(i));
        for (auto& x : p.maps[i]) x /= dr;
        at += map_size(i);
    }
    return p;
}

// ---- prior.py: the controls a seed starts from -------------------------------------------------

const std::vector<Dials>& Reader::propose(Instrument k, const char* role, const std::vector<uint64_t>& seeds, double hz) {
    std::ostringstream key;
    key << k << (role ? role : "") << ' ' << seeds[0] << ' ' << seeds.size() << ' ' << hz;
    for (auto it = proposals_.begin(); it != proposals_.end(); ++it)
        if (it->key == key.str()) {
            proposals_.splice(proposals_.begin(), proposals_, it);
            return proposals_.front().rows;
        }
    const double *m = &center_[k * CONTROLS], *s = &scale_[k * CONTROLS];
    VecF inputs(2 * CONTROLS, 0.0f), noise;
    Dials fixed{};
    if (hz > 0) {
        inputs[PITCH] = (float)clamp((std::log2(hz) - m[PITCH]) / s[PITCH], -3, 3);
        inputs[CONTROLS + PITCH] = fixed[PITCH] = 1;
    }
    for (uint64_t seed : seeds) {
        const VecF z = torch_randn(seed + 128771, CONTROLS);
        noise.insert(noise.end(), z.begin(), z.end());
    }
    const VecF drawn = nets_.intent(k, std::move(noise), inputs, (int)seeds.size());
    std::vector<Dials> rows(seeds.size());
    for (size_t r = 0; r < rows.size(); r++) {
        Dials& z = rows[r];
        for (int i = 0; i < CONTROLS; i++) z[i] = fixed[i] ? inputs[i] : (float)(0.85 * clamp(drawn[r * CONTROLS + i], -3, 3));
        if (role) { // open and closed hats, rides and crashes
            const std::string all = std::string("cond.") + CLASSES[k], one = std::string("cond.") + role;
            const HostArray &mean = nets_.array(all + ".mean"), &spread = nets_.array(all + ".spread");
            const HostArray &to = nets_.array(one + ".mean"), &width = nets_.array(one + ".spread");
            for (int i = 0; i < CONTROLS; i++)
                z[i] = (float)clamp(to[i] + (z[i] - 0.85 * mean[i]) * clamp(width[i] / spread[i], 0.55, 1), -3, 3);
            order_times(z, fixed, k, -1e300, 1e300);
        }
        order_times(z, fixed, k, 0, LONGEST);
        const auto keep = [&](int j, double low, double high) {
            if (!fixed[j]) z[j] = (float)clamp(z[j], std::max(-3.0, (low + 1e-5 - m[j]) / s[j]), std::min(3.0, (high - 1e-5 - m[j]) / s[j]));
        };
        keep(WIDTH, 10 * std::log10(0.0002), 10 * std::log10(0.5002));
        keep(PITCH, std::log2(6.0 * RATE / 8192), std::log2(278.0 * RATE / 8192));
    }
    proposals_.push_front({ key.str(), std::move(rows) });
    if (proposals_.size() > 16) proposals_.pop_back();
    return proposals_.front().rows;
}

Dials Reader::initial(const Request& r) {
    Dials z = propose(r.instrument, nullptr, { r.seed }, r.hz)[0];
    z[WIDTH] = 0;
    const double *m = &center_[r.instrument * CONTROLS], *s = &scale_[r.instrument * CONTROLS];
    double lo[3], hi[3], t[3];
    for (int i = 0; i < 3; i++) {
        lo[i] = std::max(-3.0, (1e-5 - m[i]) / s[i]);
        hi[i] = std::min(3.0, (LAST - 1e-5 - m[i]) / s[i]);
        t[i] = m[i] + s[i] * clamp(z[i], lo[i], hi[i]);
    }
    for (int i = 0; i < 3; i++) {
        double top = 1e300;
        for (int j = i; j < 3; j++) top = std::min(top, m[j] + s[j] * hi[j]);
        for (int j = i + 1; j < 3; j++) top = std::min(top, t[j]);
        const double v = std::min(top, std::max(std::max(m[i] + s[i] * lo[i], i ? t[i - 1] : 0.0), t[i]));
        if (std::fabs(v - t[i]) > 1e-9 || !(lo[i] <= z[i] && z[i] <= hi[i])) {
            z[i] = (float)clamp((v - m[i]) / s[i], -3, 3);
            t[i] = v;
        }
    }
    return z;
}

// ---- reader.py: a starting shape for a named kind of drum --------------------------------------

static Vec likely(const HostArray& kernel, const Dials& z) { // softmax over the kinds
    const size_t n = kernel.shape[1];
    Vec p(n);
    double top = -1e300, sum = 0;
    for (size_t j = 0; j < n; j++) {
        p[j] = kernel[11 * n + j];
        for (int i = 0; i < 11; i++) p[j] += z[COLUMNS[i]] * kernel[i * n + j];
        top = std::max(top, p[j]);
    }
    for (auto& v : p) sum += v = std::exp(v - top);
    for (auto& v : p) v /= sum;
    return p;
}

void Reader::start(const Request& r, const std::vector<Cue>& used, const Dials& base, double patch, const Dials& locked, Dials& z, Plan& info) {
    const Instrument k = r.instrument;
    std::vector<Cue> named;
    for (const auto& c : used) if (c.kind == words::Family) named.push_back(c);
    if (named.empty() && k == PERC) {
        for (const auto& c : parse(HINT, r.prompt, nullptr)) if (c.kind == words::Family) named.push_back(c);
        if (named.size() != 1 || named[0].name != "tom") return;
    }
    if (named.size() != 1 || named[0].amount <= 0) return;
    const Cue& cue = named[0];
    const double amount = std::min(1.0, patch * std::min(1.0, cue.amount));
    Dials target{};
    double keep = 0.78, pull = 1;
    if (k == HAT || k == CYMBAL) {
        const bool known = k == HAT ? cue.name == "closed" || cue.name == "open" : cue.name == "ride" || cue.name == "crash";
        if (!known) return;
        target = propose(k, cue.name.c_str(), { r.seed }, 0)[0];
        keep = 0.60;
        pull = 0.82;
        info.notes.push_back("Starts from a typical " + cue.name + " " + CLASSES[k]);
    } else if (k == CLAP || k == PERC) {
        static const std::map<std::string, int> goals[2] = {
            { { "hands", 0 }, { "machine clap", 1 }, { "finger snap", 2 }, { "snare clap", 3 } },
            { { "tom", 0 }, { "wood block", 1 }, { "bell", 2 }, { "shaker", 3 }, { "hand clap", 4 } } };
        const auto it = goals[k == PERC].find(cue.name);
        if (it == goals[k == PERC].end()) return;
        const int goal = it->second;
        int hand = -1; // hand drums in general, congas or bongos
        if (k == PERC && goal == 0) {
            static const std::set<std::string> toms = { "tom", "toms", "tom drum", "floor tom", "rack tom", "resonant drum" };
            const std::string& t = cue.term;
            hand = toms.count(t) ? -1 : t == "conga" || t == "congas" ? 1 : t == "bongo" || t == "bongos" ? 2 : 0;
        }
        // The same bank of candidates for every wording and amount.
        std::vector<uint64_t> seeds;
        for (int j = 0; j < (k == CLAP ? 32 : 96); j++) seeds.push_back(r.seed + (uint64_t)j * 65537);
        std::vector<Dials> bank = propose(k, nullptr, seeds, 0);
        bank[0] = base;
        const HostArray &kernel = nets_.array(k == CLAP ? "cond.family.2" : "cond.family.5");
        const HostArray &centers = nets_.array("cond.register.centers"), &metrics = nets_.array("cond.register.metrics");
        double best = -1e300;
        for (const auto& c : bank) {
            double far = 0;
            for (int i : COLUMNS) far += sq((double)c[i] - base[i]) / 11;
            const double p = likely(kernel, c)[goal];
            double score = std::log(p + 1e-6) - 0.060 * far;
            if (hand >= 0) {
                Vec d(11);
                for (int i = 0; i < 11; i++) d[i] = c[COLUMNS[i]] - centers[hand * 11 + i];
                score = std::log(0.025 + p) - 0.15 * dot(times(d, Rows(metrics, hand), 11), d) - 0.06 * far;
            }
            if (score > best) best = score, target = c;
        }
        info.notes.push_back("Starts from a typical " + cue.term);
    } else {
        return;
    }
    Vec step(11);
    for (int i = 0; i < 11; i++) {
        const int c = COLUMNS[i];
        step[i] = pull * amount * ((double)target[c] - base[c]) + (1 - keep * amount) * ((double)z[c] - base[c]);
    }
    z = suggest(base, step, k, 1, locked);
}

Plan Reader::plan(const Request& r) {
    const int k = r.instrument;
    const Dials base = initial(r);
    Dials locked{};
    locked[PITCH] = r.hz > 0;
    const double patch = r.frozen ? 0 : r.amount * r.suggest;
    const std::string prompt = r.amount > 0 ? r.prompt : "";

    Plan p;
    std::vector<Cue> used;
    const std::vector<Cue> cues = parse(k, prompt, &p.unmatched);
    const Direction d = direction(k, cues, p, used, p.unmatched);
    Mix m = anchored(k, d, used, base, patch, locked, p);

    // How much to trust known words, and how much the sentence encoder.
    double known = 1, free = 0;
    if (!p.unmatched.empty()) {
        const double extra = (double)p.unmatched.size(), count = (double)used.size();
        free = used.empty() ? 1 : std::min(0.86, 0.12 + 0.83 * extra / (count + extra));
        for (const auto& c : used)
            if (c.kind == words::Family || c.kind == words::Association || c.kind == words::Machine) free = std::min(free, 0.55);
        known = 1 - free;
    }
    Vec values;
    if (free && !project(k, prompt, values)) {
        p.notes.push_back("No text features for this spelling. Using any matched cues alone.");
        free = 0;
    }
    const auto blend = [&](const Vec& v, double strength, double ours, double mapped) { // another complete response
        Parts o = separate(k, v);
        for (auto& x : o.z) x *= strength;
        const Dials z = suggest(base, o.z, k, patch, locked);
        const Vec offset = times(o.c, Rows(nets_.array("cond.weights"), k), 704);
        for (int i = 0; i < CONTROLS; i++) m.z[i] = (float)(ours * m.z[i] + mapped * z[i]);
        for (int i = 0; i < 704; i++) m.offset[i] = (float)(ours * m.offset[i] + mapped * LEARNED * offset[i]);
        for (int i = 0; i < 64; i++) m.shift[i] = (float)(ours * m.shift[i] + mapped * JOINT * o.r[i]);
        for (int i = 0; i < 3; i++)
            for (size_t j = 0; j < m.color[i].size(); j++) m.color[i][j] = ours * m.color[i][j] + mapped * o.maps[i][j];
    };
    if (free) {
        if (used.empty()) p.notes.push_back("Interpreted the whole phrase from listening descriptions.");
        blend(values, 1.55, known, free);
        if (!patch) m.z = base;
    }

    // Genres also bring in sounds that are typical of them. Every cue counts here, matched or not.
    std::map<std::string, double> scenes;
    double modifiers = 0, evidence = 0;
    for (const auto& c : cues) {
        static const std::set<std::string> sources = { "acoustic", "drum machine", "analog", "synth", "foley" };
        if (c.amount <= 0) {
            scenes.clear();
            break;
        }
        if (c.kind != words::Scene && c.kind != words::Association && !sources.count(c.name) && !(c.kind == words::Sound && c.name == "lofi")) {
            modifiers++;
            continue;
        }
        std::vector<std::string> names;
        std::istringstream in(c.name);
        for (std::string s; std::getline(in, s, ',');) {
            if (!s.empty() && s[0] == ' ') s.erase(0, 1);
            if (std::find(std::begin(words::scenes), std::end(words::scenes), s) != std::end(words::scenes)) names.push_back(s);
        }
        for (const auto& s : names) scenes[s] = std::max(scenes[s], c.amount / (double)names.size());
    }
    for (const auto& s : scenes) evidence += s.second;
    if (evidence > 0) {
        std::vector<std::string> rest;
        parse(k, prompt, &rest);
        const double ratio = evidence / (evidence + 1.2 * modifiers + 0.26 * (double)rest.size());
        const double share = 0.72 * std::pow(ratio, 0.78) * std::min(evidence, 1.0);
        const Rows glossary(nets_.array("cond.glossary"), k);
        Vec x(TEXT, 0.0);
        for (int s = 0; s < SCENES; s++) {
            const auto it = scenes.find(words::scenes[s]);
            if (it != scenes.end()) for (int i = 0; i < TEXT; i++) x[i] += glossary[(size_t)s * TEXT + i] * it->second / evidence;
        }
        blend(x, 1.65, 1 - share, share);
        p.notes.push_back("Includes typical sounds associated with the requested style.");
    }
    if (patch > 0) start(r, used, base, patch, locked, m.z, p);

    p.proposal = p.z = m.z;
    Dials fixed = locked;
    bool edited = false, timing = false;
    for (int i = 0; i < CONTROLS; i++) {
        if (i == WIDTH || locked[i] || !(r.frozen || r.held[i])) continue;
        p.z[i] = r.held[i] ? r.knobs[i] : r.base[i];
        fixed[i] = 1;
        edited = true;
        timing |= i < 3;
    }
    if (edited && timing) {
        const auto possible = [&] {
            order_times(p.z, fixed, k, 0, LAST);
            double t[3];
            for (int i = 0; i < 3; i++) t[i] = center_[k * CONTROLS + i] + scale_[k * CONTROLS + i] * p.z[i];
            return ordered(t) && t[2] <= LAST + 1e-6;
        };
        const Dials asked = p.z;
        if (!possible()) { // Drumform refuses these. Here the held times move as little as they can, and push the frozen ones.
            p.z = asked;
            timeline((Instrument)k).fit({ r.held[0], r.held[1], r.held[2] }, p.z.data());
            for (int i = 0; i < 3; i++) if (!locked[i] && !r.held[i]) fixed[i] = 0;
            if (!possible()) throw std::invalid_argument("Attack, body and decay cannot have those times together");
        }
    }
    for (auto& v : m.offset) v = (float)(v * r.amount);
    for (auto& v : m.shift) v = (float)(v * r.amount);
    p.offset = std::move(m.offset);
    p.shift = std::move(m.shift);
    p.color = std::move(m.color);
    p.strength = COLOR * r.amount;
    for (const auto& c : used) p.cues.push_back(c.term);
    return p;
}

// ---- color.py ----------------------------------------------------------------------------------

namespace {
struct Layout { int n; std::vector<double> ms, hz; };
const Layout GRIDS[3] = {
    { 256, { 1, 3, 6, 10, 16, 26, 42, 70, 112, 180, 290, 470 },
      { 500, 1000, 1500, 2000, 2700, 3600, 4800, 6000, 7100, 8200, 9600, 11500, 13700, 16000, 19000 } },
    { 1024, { 6, 14, 25, 45, 76, 123, 200, 330, 500 },
      { 200, 330, 500, 720, 1000, 1280, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 9600, 11500, 13500, 16000, 19000 } },
    { 4096, { 21, 48, 90, 150, 240, 400 },
      { 42, 62, 83, 105, 133, 165, 200, 245, 300, 360, 430, 515, 630, 770, 900, 1080, 1400, 1800, 2400, 3250, 4800, 8000, 12500, 16000 } },
};

// Linear interpolation from cell centers to single rows or bins.
struct Hat {
    std::vector<int> left;
    Vec right; // weight of left + 1
    int cells;
    Hat(const std::vector<int>& nodes, int n) : left(n), right(n), cells((int)nodes.size()) {
        Vec c(cells);
        for (int i = 0; i < cells; i++) c[i] = (nodes[i] + (i + 1 < cells ? nodes[i + 1] : n) - 1) * 0.5;
        for (int i = 0; i < n; i++) {
            int j = 0;
            while (j < cells - 2 && i >= c[j + 1]) j++;
            left[i] = j;
            right[i] = clamp((i - c[j]) / (c[j + 1] - c[j]), 0, 1);
        }
    }
    Vec spread(const double* cell, size_t stride = 1) const {
        Vec v(left.size());
        for (size_t i = 0; i < v.size(); i++) v[i] = cell[left[i] * stride] * (1 - right[i]) + cell[(left[i] + 1) * stride] * right[i];
        return v;
    }
    Vec gather(const Vec& v) const {
        Vec s(cells, 0.0);
        for (size_t i = 0; i < v.size(); i++) s[left[i]] += v[i] * (1 - right[i]), s[left[i] + 1] += v[i] * right[i];
        return s;
    }
};

Vec spread(const double* cells, const Hat& t, const Hat& f) { // both axes
    Vec rows, out(t.left.size() * f.left.size());
    for (int r = 0; r < t.cells; r++) {
        const Vec v = f.spread(cells + (size_t)r * f.cells);
        rows.insert(rows.end(), v.begin(), v.end());
    }
    const size_t n = f.left.size();
    for (size_t b = 0; b < n; b++) {
        const Vec v = t.spread(&rows[b], n);
        for (size_t r = 0; r < v.size(); r++) out[r * n + b] = v[r];
    }
    return out;
}

Vec correction(const Vec& x, const Vec& effect, int g, double amount) {
    constexpr double KNEE = 10, PROTECT = 0.8, DB = 3.0103;
    const Layout& l = GRIDS[g];
    const int n = l.n, hop = n / 4, rows = N / hop + 3, bins = n / 2 + 1, pad = 3 * hop;
    const auto bin = [&](double hz) { return (int)std::ceil(hz * n / RATE - 1e-12); };
    std::vector<int> ti = { 0 }, fi = { 0 }, wi = { 0 };
    for (double ms : l.ms) ti.push_back((int)std::ceil((ms * RATE / 1000 + PREROLL) / hop) + 1);
    for (double hz : l.hz) fi.push_back(bin(hz));
    for (double hz : { 200.0, 1000.0, 2000.0, 8000.0, 16000.0 }) wi.push_back(bin(hz));
    const Hat t(ti, rows), f(fi, bins), wide(wi, bins);

    Vec window(n), frame(n), p((size_t)rows * bins), zone(bins);
    for (int i = 0; i < n; i++) window[i] = 0.5 - 0.5 * std::cos(2 * PI * i / n);
    for (int b = 0; b < bins; b++) { // short windows for the top, long ones for the bass
        const double hz = (double)b * RATE / n, a = clamp((hz - 300) / 540, 0, 1), c = clamp((hz - 2300) / 2750, 0, 1);
        zone[b] = g == 0 ? c : g == 1 ? a - c : 1 - a;
    }
    std::vector<CVec> z(rows);
    Vec cells((size_t)t.cells * f.cells, 0.0);
    double top = 0, total = 0;
    for (int r = 0, rc = 0; r < rows; r++) {
        for (int i = 0; i < n; i++) {
            const int at = r * hop + i - pad;
            frame[i] = at >= 0 && at < N ? x[at] * window[i] : 0.0;
        }
        z[r] = rfft(frame);
        while (rc + 1 < t.cells && r >= ti[rc + 1]) rc++;
        for (int b = 0, fc = 0; b < bins; b++) {
            while (fc + 1 < f.cells && b >= fi[fc + 1]) fc++;
            const double v = p[(size_t)r * bins + b] = std::norm(z[r][b]);
            cells[(size_t)rc * f.cells + fc] += v;
            top = std::max(top, v);
            total += v;
        }
    }
    for (int r = 0; r < t.cells; r++)
        for (int b = 0; b < f.cells; b++)
            cells[(size_t)r * f.cells + b] /= (double)((r + 1 < t.cells ? ti[r + 1] : rows) - ti[r]) * ((b + 1 < f.cells ? fi[b + 1] : bins) - fi[b]);
    const Vec average = spread(cells.data(), t, f), power = spread(effect.data(), t, f), peaks = spread(&effect[effect.size() / 2], t, f);
    const double floor = std::max(1e-15, top * 1e-8), base = total * 1e-7 + 1e-14;
    Vec db(p.size());
    for (size_t i = 0; i < p.size(); i++) // favor strong bins over diffuse energy where asked
        db[i] = amount * power[i] + clamp(0.28 * amount * peaks[i], -0.50, 0.7) * DB * clamp(std::log2((p[i] + floor) / (average[i] + floor)), -4, 4);

    // Give back part of what the edit takes from each broad band and time window.
    const auto sums = [&](const Vec* gains, Vec& by_time, Vec& by_band) {
        by_time.assign(rows, 0.0);
        by_band.assign(bins, 0.0);
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < bins; b++) {
                const size_t i = (size_t)r * bins + b;
                const double v = gains ? p[i] * (std::exp2(KNEE / DB * std::tanh((*gains)[i] / KNEE)) * zone[b] + 1 - zone[b]) : p[i];
                by_time[r] += v;
                by_band[b] += v;
            }
        by_time = t.gather(by_time);
        by_band = wide.gather(by_band);
    };
    Vec time0, band0, time1, band1;
    sums(nullptr, time0, band0);
    for (int pass = 0; pass < 2; pass++) {
        sums(&db, time1, band1);
        for (size_t i = 0; i < band1.size(); i++) band1[i] = DB * PROTECT * std::log2((band0[i] + base) / (band1[i] + base));
        const Vec by_band = wide.spread(band1.data());
        for (size_t i = 0; i < db.size(); i++) db[i] += by_band[i % bins];
        sums(&db, time1, band1);
        for (size_t i = 0; i < time1.size(); i++) time1[i] = DB * PROTECT * std::log2((time0[i] + base) / (time1[i] + base));
        const Vec by_time = t.spread(time1.data());
        for (size_t i = 0; i < db.size(); i++) db[i] += by_time[i / bins];
    }
    Vec out(N, 0.0);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < bins; b++) z[r][b] *= (std::exp2(KNEE / (2 * DB) * std::tanh(db[(size_t)r * bins + b] / KNEE)) - 1) * zone[b];
        const Vec w = irfft(z[r], n);
        for (int i = 0; i < n; i++) {
            const int at = r * hop + i - pad;
            if (at >= 0 && at < N) out[at] += w[i] * window[i] / 1.5;
        }
    }
    return out;
}
} // namespace

Vec colorize(const Vec& x, const Plan& plan) {
    bool any = false;
    for (const auto& e : plan.color) for (double v : e) any |= v != 0;
    if (!plan.strength || !any) return x;
    Vec delta(N, 0.0), local(N), change(N), y(N);
    for (int g = 0; g < 3; g++) {
        const Vec d = correction(x, plan.color[g], g, plan.strength);
        for (int i = 0; i < N; i++) delta[i] += d[i];
    }
    for (int i = 0; i < N; i++) local[i] = x[i] * x[i], change[i] = delta[i] * delta[i];
    local = box(local, 127);
    change = box(change, 127);
    const double floor = std::max(1e-20, peak(local) * 1e-8);
    for (int i = 0; i < N; i++) { // no swell before the strike, and nothing large in quiet spots
        const double gate = std::sqrt(std::min(1.0, std::max(local[i], 0.0) * 1.65 / (std::max(change[i], 0.0) + floor)));
        y[i] = x[i] + delta[i] * std::min(gate, clamp((i - PREROLL + 72) / 100.0, 0, 1));
    }
    const double g = std::sqrt(dot(x, x) / std::max(dot(y, y), 1e-22));
    for (auto& v : y) v = (float)(v * g);
    return y;
}

} // namespace drumform
