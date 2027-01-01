#include "sculpt.h"

namespace drumform {
namespace {

using Marks = std::array<int, EDGES>;
using Four = std::array<double, TONES>;
constexpr double SHARES[EDGES] = { 0.1, 0.5, 0.95 }, PARTS[4] = { 0.1, 0.4, 0.45, 0.05 };

Vec power(const Audio& x) {
    Vec p(x[0].size(), 0.0);
    for (const auto& c : x) for (size_t i = 0; i < p.size(); i++) p[i] += c[i] * c[i];
    return p;
}

Marks landmarks(const Vec& p) {
    Vec c(p.size());
    double s = 0;
    for (size_t i = 0; i < p.size(); i++) c[i] = s += p[i];
    if (!(s > 1e-18)) throw std::runtime_error("Need a non-silent hit");
    Marks m;
    for (int i = 0; i < EDGES; i++) m[i] = (int)(std::lower_bound(c.begin(), c.end(), SHARES[i] * s) - c.begin());
    return m;
}
double to_ms(int mark) { return std::max(0.0, (mark - PREROLL) * 1000.0 / RATE); }

double step(double x) { const double v = clamp(x, 0, 1); return v * v * (3 - 2 * v); }

Vec windows(const Marks& target, int n) { // n x 4, each row sums to one
    const double most[EDGES] = { 0.012, 0.035, 0.090 };
    double width[EDGES];
    for (int i = 0; i < EDGES; i++) {
        const int before = target[i] - (i ? target[i - 1] : 0), after = (i < 2 ? target[i + 1] : n) - target[i];
        width[i] = clamp(std::min(before, after) * 0.62, RATE * 0.0015, RATE * most[i]);
    }
    Vec w((size_t)n * 4);
    for (int i = 0; i < n; i++) {
        const double a = step((i - target[0]) / width[0] + 0.5), b = std::min(a, step((i - target[1]) / width[1] + 0.5));
        const double c = std::min(b, step((i - target[2]) / width[2] + 0.5));
        double* r = &w[(size_t)i * 4];
        r[0] = 1 - a, r[1] = a - b, r[2] = b - c, r[3] = c;
    }
    return w;
}

// A smooth gain that puts the energy landmarks on `target`, within `limit` dB.
VecF envelope(const Vec& p, const Marks& target, double limit, const Vec* given = nullptr) {
    const int n = (int)p.size();
    if (landmarks(p) == target) return VecF(n, 1.0f);
    const Vec own = given ? Vec() : windows(target, n);
    const Vec& masks = given ? *given : own;
    double total = 0, chunk[4][4] = {};
    for (double v : p) total += v;
    total = std::max(total, 1e-18);
    for (int i = 0, part = 0; i < n; i++) {
        while (part < 3 && i >= target[part]) part++;
        for (int j = 0; j < 4; j++) chunk[part][j] += p[i] / total * masks[(size_t)i * 4 + j];
    }
    for (int e = 0; e < EDGES; e++) // a boundary sample belongs half to each side
        for (int j = 0; j < 4; j++) {
            const double half = 0.5 * p[target[e]] / total * masks[(size_t)target[e] * 4 + j];
            chunk[e][j] += half;
            chunk[e + 1][j] -= half;
        }
    Four gain{};
    const double cap = limit * std::log(10.0) / 10;
    for (int pass = 0; pass < 6; pass++) {
        double dc[4][4], rel[4], mean = 0, average[4] = { 0 }, a[4][4], b[4], most = 0;
        for (int r = 0; r < 4; r++) {
            double e = 1e-9;
            for (int j = 0; j < 4; j++) e += dc[r][j] = chunk[r][j] * std::exp(gain[j]);
            for (int j = 0; j < 4; j++) average[j] += (dc[r][j] /= e) / 4;
            mean += (rel[r] = std::log(e / PARTS[r])) / 4;
        }
        for (int i = 0; i < 4; i++) {
            b[i] = 0.005 * gain[i];
            for (int r = 0; r < 4; r++) b[i] += (dc[r][i] - average[i]) * (rel[r] - mean);
            for (int j = 0; j < 4; j++) {
                a[i][j] = i == j ? 0.015 : 0.0;
                for (int r = 0; r < 4; r++) a[i][j] += (dc[r][i] - average[i]) * (dc[r][j] - average[j]);
            }
        }
        solve4(a, b, 4);
        for (int i = 0; i < 4; i++) {
            gain[i] -= clamp(b[i], -0.95, 0.95);
            most = std::max(most, std::fabs(b[i]));
        }
        const double lo = *std::min_element(gain.begin(), gain.end()), hi = *std::max_element(gain.begin(), gain.end());
        for (auto& g : gain) g = (g - 0.5 * (lo + hi)) * std::min(1.0, cap / std::max(hi - lo, 1e-12));
        if (most < 1e-4) break;
    }
    Vec ratio(n);
    double scale = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < 4; j++) ratio[i] += masks[(size_t)i * 4 + j] * std::exp(gain[j]);
        scale += p[i] / total * ratio[i];
    }
    VecF out(n);
    for (int i = 0; i < n; i++) out[i] = (float)std::sqrt(ratio[i] / std::max(scale, 1e-12));
    return out;
}

using Sos = std::vector<std::array<double, 6>>;
Sos filters(const Four& gains) { // low shelf, two broad peaks, high shelf
    const double hz[TONES] = { 178, 488, 4250, 8360 };
    Sos out;
    for (int j = 0; j < TONES; j++) {
        if (!gains[j]) continue;
        const double w0 = 2 * PI * hz[j] / RATE, c = std::cos(w0), s = std::sin(w0), a = std::pow(10.0, gains[j] / 40);
        std::array<double, 6> f;
        if (j == 0 || j == 3) {
            const double sign = j ? -1 : 1, p = a + 1, m = a - 1, w = std::sqrt(2 * a) * s;
            f = { a * (p - sign * m * c + w), sign * 2 * a * (m - sign * p * c), a * (p - sign * m * c - w),
                  p + sign * m * c + w, -sign * 2 * (m + sign * p * c), p + sign * m * c - w };
        } else {
            const double q = s / (2 * 0.79);
            f = { 1 + q * a, -2 * c, 1 - q * a, 1 + q / a, -2 * c, 1 - q / a };
        }
        const double a0 = f[3];
        for (auto& v : f) v /= a0;
        out.push_back(f);
    }
    return out;
}

constexpr int SPAN = 882, BINS = SPAN / 2 + 1;
int band_of(int bin) { // five bands, or 5 for the top
    const double hz[5] = { 175, 975, 1975, 7975, 15975 };
    int b = 0;
    while (b < 5 && hz[b] < bin * 50.0) b++;
    return b;
}

// Band balance in dB, and its response to each filter's gain.
void spectrum(const Audio& x, Four& level, std::array<double, TONES * TONES>& jac) {
    static const auto response = [] { // dB at each bin per dB of each filter
        std::vector<Four> r(BINS);
        for (int j = 0; j < TONES; j++) {
            Four one{};
            one[j] = 1;
            const auto f = filters(one)[0];
            for (int i = 0; i < BINS; i++) {
                const Cplx z = std::polar(1.0, -2 * PI * i / SPAN);
                r[i][j] = 20 * std::log10(std::max(1e-20, std::abs((f[0] + z * (f[1] + z * f[2])) / (1.0 + z * (f[4] + z * f[5])))));
            }
        }
        return r;
    }();
    Vec spec(BINS, 0.0), w(SPAN);
    for (const auto& c : x)
        for (int i = 0; i < 100; i++) {
            const int start = (int)std::nearbyint(i * RATE * 0.005) - SPAN / 2;
            for (int j = 0; j < SPAN; j++) {
                const int at = start + j;
                w[j] = at >= 0 && at < (int)c.size() ? (float)c[at] * (0.5 - 0.5 * std::cos(2 * PI * j / SPAN)) : 0.0;
            }
            const CVec z = rfft(w);
            for (int j = 0; j < BINS; j++) spec[j] += std::norm(z[j]);
        }
    double total = 0, p[5], g[5][TONES] = {};
    for (double v : spec) total += v;
    std::fill_n(p, 5, std::max(1e-20, total * 1e-7));
    for (int i = 0; i < BINS; i++) {
        const int b = band_of(i);
        if (b == 5) continue;
        p[b] += spec[i];
        for (int j = 0; j < TONES; j++) g[b][j] += spec[i] * response[i][j];
    }
    const int num[TONES] = { 0, 1, 3, 4 };
    const bool den[TONES][5] = { { 0, 1, 1, 1, 1 }, { 0, 0, 1, 0, 0 }, { 0, 0, 1, 0, 0 }, { 0, 0, 0, 1, 0 } };
    for (int r = 0; r < TONES; r++) {
        double v = 0;
        for (int b = 0; b < 5; b++) if (den[r][b]) v += p[b];
        level[r] = 10 * std::log10(p[num[r]] / v);
        for (int j = 0; j < TONES; j++) {
            jac[r * TONES + j] = g[num[r]][j] / p[num[r]];
            for (int b = 0; b < 5; b++) if (den[r][b]) jac[r * TONES + j] -= g[b][j] / v;
        }
    }
}

Four bounded_eq(Four g, const std::array<double, TONES * TONES>& jac, const Four& err, bool compensate) {
    constexpr double REG = 0.005;
    double h[4][4], rhs[4], a[4][4], d[4];
    for (int i = 0; i < 4; i++) {
        rhs[i] = -REG * g[i];
        for (int r = 0; r < 4; r++) rhs[i] += jac[r * 4 + i] * err[r];
        for (int j = 0; j < 4; j++) {
            h[i][j] = i == j ? 0.031 + REG : 0.0;
            for (int r = 0; r < 4; r++) h[i][j] += jac[r * 4 + i] * jac[r * 4 + j];
        }
    }
    std::copy_n(&h[0][0], 16, &a[0][0]);
    std::copy_n(rhs, 4, d);
    solve4(a, d, 4);
    bool fixed[4] = { false };
    for (int pass = 0; compensate && pass < 4; pass++) { // refit the rest when a filter hits its limit
        int j = 0, free[4], n = 0;
        double worst = -1e300;
        for (int i = 0; i < 4; i++) {
            const double excess = fixed[i] ? 0.0 : std::fabs(g[i] + d[i]) - 10;
            if (excess > worst) worst = excess, j = i;
        }
        if (worst <= 0) break;
        fixed[j] = true;
        d[j] = std::copysign(10.0, g[j] + d[j]) - g[j];
        for (int i = 0; i < 4; i++) if (!fixed[i]) free[n++] = i;
        if (!n) break;
        double b[4];
        for (int r = 0; r < n; r++) {
            b[r] = rhs[free[r]];
            for (int i = 0; i < 4; i++) if (fixed[i]) b[r] -= h[free[r]][i] * d[i];
            for (int c = 0; c < n; c++) a[r][c] = h[free[r]][free[c]];
        }
        solve4(a, b, n);
        for (int r = 0; r < n; r++) d[free[r]] = b[r];
    }
    for (int i = 0; i < 4; i++) g[i] = clamp(g[i] + clamp(d[i], -6, 6), -10, 10);
    return g;
}

void scale(Audio& x, double g) { for (auto& c : x) for (auto& v : c) v *= g; }

} // namespace

Sculptor::Sculptor(Audio hit) : x_(std::move(hit)), power_(power(x_)), marks_(landmarks(power_)) {
    for (int i = 0; i < EDGES; i++) times[i] = to_ms(marks_[i]);
    spectrum(x_, levels, jac_);
}

Audio Sculptor::render(const Edits& e, Limits& limits) const {
    const int n = (int)x_[0].size();
    Marks target = marks_;
    bool timing = false;
    for (int i = 0; i < EDGES; i++) {
        if (e.times[i] < 0) continue;
        timing = true;
        if (e.times[i] > (n - 1 - PREROLL) * 1000.0 / RATE) throw std::invalid_argument("A timing edit is past the end of the hit");
        if (!(e.times[i] == 0 && marks_[i] <= PREROLL)) target[i] = PREROLL + (int)std::nearbyint(RATE * e.times[i] / 1000);
    }
    if (target[0] > target[1] || target[1] > target[2]) throw std::invalid_argument("Attack, body and decay must be in order");
    Four eq{}, g{};
    int moved = 0;
    for (int i = 0; i < TONES; i++) {
        eq[i] = e.absolute ? e.levels[i] - levels[i] : e.tone[i];
        limits.clipped[i] = e.absolute && std::fabs(eq[i]) > 12;
        moved += (eq[i] = clamp(eq[i], -12, 12)) != 0;
    }
    Audio ref = x_;
    Four current = levels;
    auto jac = jac_;
    if (e.side_db) {
        if (x_.size() != 2) throw std::invalid_argument("Stereo width needs a two-channel hit");
        const double k = db20(e.side_db) - 1;
        for (int i = 0; i < n; i++) {
            const double side = (x_[0][i] - x_[1][i]) * 0.5 * k;
            ref[0][i] += side;
            ref[1][i] -= side;
        }
        spectrum(ref, current, jac);
    }
    Audio y = ref;
    if (!moved && target == marks_ && !e.side_db) return y;
    double range = 0;
    const Vec masks = timing || e.link ? windows(target, n) : Vec();
    for (int pass = 0; pass < 5; pass++) { // measure, correct, and filter the source again
        if (moved || (e.link && pass)) {
            Four err;
            double worst = 0;
            for (int i = 0; i < TONES; i++) worst = std::max(worst, std::fabs(err[i] = levels[i] + eq[i] - current[i]));
            if (pass && worst < 0.06) break;
            g = bounded_eq(g, jac, err, moved >= 2);
        }
        const Sos sos = filters(g);
        y = ref;
        if (!sos.empty()) for (auto& c : y) c = sosfilt(sos, c);
        if (timing || e.link) {
            const VecF env = envelope(power(y), target, 12, &masks);
            for (auto& c : y) for (int i = 0; i < n; i++) c[i] *= env[i];
            range = 20 * std::log10(*std::max_element(env.begin(), env.end()) / *std::min_element(env.begin(), env.end()));
        }
        spectrum(y, current, jac);
        if (!e.link && !moved) break;
    }
    const Vec after = power(y);
    limits.envelope = range >= 12 - 1e-4 && landmarks(after) != target;
    for (int i = 0; i < TONES; i++) limits.filter[i] = std::fabs(g[i]) >= 9.9999;
    double a = 0, b = 0;
    for (double v : power_) a += v;
    for (double v : after) b += v;
    scale(y, std::min(std::min(2.0, std::sqrt(a / std::max(b, 1e-20))), 0.999 / std::max(1e-12, peak(y))));
    return y;
}

// ---- tuning.py ---------------------------------------------------------------------------------

static std::pair<double, bool> tone(const Audio& x, const VecF* env) { // strongest partial near the strike
    constexpr int NFFT = 65536;
    const int start = PREROLL - 176, stop = std::min((int)x[0].size(), PREROLL + 9261), n = stop - start;
    if (n < 0.035 * RATE) return { 0, false };
    const int fade = std::min(n / 6, 794), lo = 30, hi = 2229, r = 13;
    Vec p(NFFT / 2 + 1, 0.0);
    for (const auto& c : x) {
        Vec w(n);
        for (int i = 0; i < n; i++) {
            w[i] = c[start + i] * (env ? (*env)[start + i] : 1.0f);
            if (i >= n - fade) w[i] *= sq(std::cos(0.5 * PI * (i - n + fade) / (fade - 1)));
        }
        const CVec z = rfft(w, NFFT);
        for (size_t i = 0; i < p.size(); i++) p[i] += std::norm(z[i]);
    }
    const int i = (int)(std::max_element(p.begin() + lo, p.begin() + hi) - p.begin());
    const double a = std::log(p[i - 1] + 1e-25), b = std::log(p[i] + 1e-25), c = std::log(p[i + 1] + 1e-25);
    double near = 0, all = 0;
    for (double v : p) all += v;
    for (int j = i - r; j <= i + r; j++) near += p[j];
    const double at = i + clamp(0.5 * (c - a) / std::max(2 * b - a - c, 1e-9), -0.5, 0.5);
    return { at * RATE / NFFT, near > 0.038 * all && p[i] > 1e-12 };
}

static void preserve(const Audio& old, Audio& y) { // put the energy landmarks back after a speed change
    const Vec before = power(old), after = power(y);
    double a = 0, b = 0;
    for (double v : before) a += v;
    for (double v : after) b += v;
    if (std::min(a, b) <= 1e-18) return;
    const int n = (int)after.size();
    Marks target = landmarks(before);
    const Marks got = landmarks(after);
    if (target[2] >= n) {
        const double f = std::min(1.0, 0.8 * std::max(0.0, (double)(n - 1 - got[2]) / std::max(1, target[2] - got[2])));
        for (int i = 0; i < EDGES; i++) target[i] = (int)std::nearbyint(got[i] + (target[i] - got[i]) * f);
    }
    VecF env = envelope(after, target, 10);
    const auto [hz, reliable] = tone(y, nullptr);
    for (int pass = 0; reliable && pass < 3; pass++) { // do not let another partial take over
        const double motion = 1200 * std::fabs(std::log2(std::max(tone(y, &env).first, 1e-6) / hz));
        if (motion < 17) break;
        for (auto& v : env) v = (float)(1 + (v - 1) * std::max(0.22, 13 / motion));
    }
    for (auto& c : y) for (int i = 0; i < n; i++) c[i] *= env[i];
}

Audio transpose(const Audio& x, double semitones, bool keep_envelope) {
    if (!semitones) return x;
    const double ratio = std::pow(2.0, semitones / 12);
    const int n = (int)x[0].size(), count = std::max(PREROLL + 1, PREROLL + (int)std::nearbyint((n - PREROLL) / ratio));
    // Padding that puts the strike on a sample boundary.
    const int least = std::max(0, (int)std::ceil(PREROLL * (ratio - 1)));
    int pad = least, start = 0;
    double best = 1e300;
    for (int i = 0; i < 64; i++) {
        const double ideal = (PREROLL + least + i) / ratio - PREROLL, drift = std::fabs(ideal - std::nearbyint(ideal));
        if (drift < best) best = drift, pad = least + i, start = (int)std::nearbyint(ideal);
    }
    Audio y;
    for (const auto& c : x) {
        Vec s(pad, 0.0);
        s.insert(s.end(), c.begin(), c.end());
        s.resize(s.size() + 16, 0.0);
        y.push_back(std::move(s));
    }
    y = resample(y, ratio);
    for (auto& s : y) {
        s.resize(std::max(s.size(), (size_t)(start + count)), 0.0);
        s = Vec(s.begin() + start, s.begin() + start + count);
    }
    if (keep_envelope) preserve(x, y);
    const double top = peak(y);
    if (top > 0) scale(y, std::min(1.5, 0.8 / top));
    return y;
}

} // namespace drumform
