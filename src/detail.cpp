#include "detail.h"
#include "rng.h"

#include <numeric>

namespace drumform {

constexpr double LN10 = 2.302585092994045684;
constexpr int BINS = 15360; // FFT pairs above 1.4 kHz, DC and Nyquist sharing the first

// ---- filament.py: paired high-frequency coefficients -------------------------------------------

// HighRotation: uniform treble coefficients to FFT pairs of the same signal decimated to 120 per hop.
// Python also interleaves the pairs for storage; both users here undo that, so this keeps them in order.
namespace {
class HighRotation {
public:
    HighRotation() : cosine_(W * W), phase_(BINS) {
        for (int i = 0; i < W; i++)
            for (int j = 0; j < W; j++) cosine_[i * W + j] = std::cos(PI / W * (i + 0.5) * (j + 0.5)) * std::sqrt(2.0 / W);
        for (int i = 0; i < H; i++) {
            c_[i] = std::cos(PI * (i + 0.5) / (4 * H));
            s_[i] = std::sin(PI * (i + 0.5) / (4 * H));
        }
        // Cancel the same-bin phase shift between the 128 and 120 wide grids.
        Vec cross(256 * 240, 0.0);
        const bool sides[3][2] = { { false, true }, { true, true }, { true, false } };
        const double count[3] = { 1, 254, 1 };
        for (int b = 0; b < 3; b++) {
            const Vec p = basis(128, sides[b][0], sides[b][1]), q = basis(120, sides[b][0], sides[b][1]);
            for (int r = 0; r < 120; r++)
                for (int i = 0; i < 256; i++) {
                    const double v = count[b] * p[r * 256 + i];
                    if (v) for (int j = 0; j < 240; j++) cross[i * 240 + j] += v * q[r * 240 + j];
                }
        }
        const int n = 491520;
        CVec impulse(n, 0.0);
        for (int i = 0; i < 256; i++) {
            const int physical = i - 64;
            const Cplx carrier = std::polar(1.0, 2 * PI * physical / 32);
            for (int j = 0; j < 240; j++) impulse[((16 * (j - 60) - 15 * physical) % n + n) % n] += cross[i * 240 + j] * carrier;
        }
        fft(impulse, true);
        for (int i = 1; i < BINS; i++) phase_[i] = std::conj(impulse[i]) / std::abs(impulse[i]) * std::sqrt(2.0);
    }

    CVec forward(const Vec& x) const { // pairs; [0] holds DC and Nyquist
        const CVec z = rfft(fold(times(x), -1), true);
        CVec p(BINS);
        p[0] = { z[0].real(), z[BINS].real() };
        for (int i = 1; i < BINS; i++) p[i] = z[i] * phase_[i];
        return p;
    }
    Vec inverse(const CVec& p) const {
        CVec z(BINS + 1);
        z[0] = p[0].real();
        z[BINS] = p[0].imag();
        for (int i = 1; i < BINS; i++) z[i] = p[i] * std::conj(phase_[i]) * 0.5;
        return times(fold(irfft(z, 2 * BINS, true), 1));
    }

private:
    static constexpr int W = DETAIL, H = W / 2;

    static Vec basis(int w, bool left, bool right) { // a folded analysis block over two hops
        const int h = w / 2;
        Vec fold((size_t)w * 2 * w, 0.0), out((size_t)120 * 2 * w, 0.0);
        for (int i = 0; i < w; i++) fold[i * 2 * w + h + i] = 1;
        for (int j = 0; j < h; j++) {
            const double a = PI * (j + 0.5) / (4 * h), m = PI * (h - 1 - j + 0.5) / (4 * h);
            if (left) {
                fold[j * 2 * w + h + j] = std::cos(m);
                fold[j * 2 * w + h - 1 - j] = std::sin(m);
            }
            if (right) {
                fold[(h + j) * 2 * w + w + j] = std::cos(a);
                fold[(h + j) * 2 * w + 2 * w - 1 - j] = -std::sin(a);
            }
        }
        for (int r = 0; r < 120; r++)
            for (int i = 0; i < w; i++) {
                const double v = std::cos(PI / w * (w - 120 + r + 0.5) * (i + 0.5)) * std::sqrt(2.0 / w);
                for (int j = 0; j < 2 * w; j++) out[r * 2 * w + j] += v * fold[i * 2 * w + j];
            }
        return out;
    }
    Vec times(const Vec& x) const {
        Vec y((size_t)T * W, 0.0);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < W; i++) {
                const double v = x[(size_t)t * W + i];
                for (int j = 0; j < W; j++) y[(size_t)t * W + j] += v * cosine_[i * W + j];
            }
        return y;
    }
    Vec fold(Vec x, double sign) const {
        for (int t = 1; t < T; t++)
            for (int i = 0; i < H; i++) {
                double& l = x[(size_t)(t - 1) * W + H + i];
                double& r = x[(size_t)t * W + H - 1 - i];
                const double a = l, b = r, s = sign * s_[i];
                r = c_[i] * b + s * a;
                l = c_[i] * a - s * b;
            }
        return x;
    }
    Vec cosine_;
    double c_[H], s_[H];
    CVec phase_;
};
const HighRotation& rotation() { static const HighRotation r; return r; }
} // namespace

// Call fn(pair, band, time) over the ordered spectrum.
template <class F> static void each_pair(F fn) {
    int i = 0;
    for (int j = 0; j < TREBLE_BANDS; j++)
        for (int t = 0; t < T; t++)
            for (int m = 0; m < LINE_WIDTHS[j]; m++) fn(i++, j, t);
}

static void unit_cells(CVec& z) { // filament.normalize
    int i = 0;
    for (int j = 0; j < TREBLE_BANDS; j++)
        for (int t = 0; t < T; t++, i += LINE_WIDTHS[j]) {
            double p = 0;
            for (int m = 0; m < LINE_WIDTHS[j]; m++) p += std::norm(z[i + m]);
            const double g = 1 / std::sqrt(std::max(p / (2 * LINE_WIDTHS[j]), 1e-16));
            for (int m = 0; m < LINE_WIDTHS[j]; m++) z[i + m] *= g;
        }
}

static VecF pair_conditions(const Fields& f, Instrument k) { // 33 rows over pairs 1..BINS-1
    static const int lags[12] = { 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64 };
    const size_t n = BINS - 1;
    double moments[TREBLE_BANDS][24];
    Vec spec((size_t)TREBLE_BANDS * T * 3);
    for (int j = 0; j < TREBLE_BANDS; j++) {
        Vec p(T), db(T), shape(T);
        double top = -1e300, sum = 0, level = 0;
        for (int t = 0; t < T; t++) top = std::max(top, (double)field(f, t, 30 + j));
        for (int t = 0; t < T; t++) sum += p[t] = db10(field(f, t, 30 + j) - top);
        for (auto& v : p) v /= sum;
        const CVec z = rfft(p);
        for (int i = 0; i < 12; i++) {
            moments[j][2 * i] = z[lags[i]].real();
            moments[j][2 * i + 1] = z[lags[i]].imag();
        }
        for (int t = 0; t < T; t++) level += db10(db[t] = field(f, t, 40 + j));
        level = 10 * std::log10(level / T);
        for (int t = 0; t < T; t++) shape[t] = clamp(db[t] - level, -60.0, 40.0);
        for (int t = 0; t < T; t++) {
            double near = 0;
            for (int i = -3; i <= 3; i++) near += shape[std::min(std::max(t + i, 0), T - 1)];
            double* s = &spec[((size_t)j * T + t) * 3];
            s[0] = clamp(db[t], -100.0, 50.0) / 40;
            s[1] = shape[t] / 15;
            s[2] = (shape[t] - near / 7) / 8;
        }
    }
    VecF c(33 * n);
    int first = 0, last = -1;
    each_pair([&](int i, int j, int t) {
        const int cell = j * T + t;
        if (cell != last) first = i, last = cell;
        if (!i) return;
        const size_t at = i - 1;
        for (int m = 0; m < 24; m++) c[m * n + at] = (float)moments[j][m];
        c[24 * n + at] = (float)k - 3.5f;
        for (int m = 0; m < 3; m++) c[(25 + m) * n + at] = (float)spec[(size_t)cell * 3 + m];
        const double within = (i - first + 0.5) / LINE_WIDTHS[j];
        c[28 * n + at] = (float)((double)i / BINS);
        c[29 * n + at] = (float)(LINE_WIDTHS[j] / 10.0);
        c[30 * n + at] = (float)(within - 0.5);
        c[31 * n + at] = (float)std::cos(2 * PI * within);
        c[32 * n + at] = (float)std::sin(2 * PI * within);
    });
    return c;
}

static CVec sample_pairs(Nets& nets, bool bridge, const Fields& f, Instrument k, uint64_t seed) {
    CVec z(BINS);
    if (bridge) {
        // Start from noise that already has the predicted time and band envelopes.
        const VecF white = torch_randn(seed, 2 * BINS * 2);
        Vec drive((size_t)T * DETAIL);
        for (size_t i = 0; i < drive.size(); i++)
            drive[i] = white[2 * BINS + i] * db20(clamp(field(f, (int)(i / DETAIL), 30 + BAND_OF[i % DETAIL]), -100.0, 50.0));
        z = rotation().forward(drive);
        unit_cells(z);
        for (int i = 0; i < BINS; i++) z[i] = 0.96 * z[i] + 0.28 * Cplx(white[2 * i], white[2 * i + 1]);
    } else {
        const VecF white = torch_randn(seed, BINS * 2);
        for (int i = 0; i < BINS; i++) z[i] = { white[2 * i], white[2 * i + 1] };
    }
    const size_t n = BINS - 1;
    VecF x(2 * n);
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)z[i + 1].real();
        x[n + i] = (float)z[i + 1].imag();
    }
    x = nets.filament(bridge, std::move(x), pair_conditions(f, k));
    for (size_t i = 0; i < n; i++) z[i + 1] = { x[i], x[n + i] };
    unit_cells(z);
    return z;
}

// Keep the processed treble out of the pre-roll and the first hops.
static Vec guarded(const Vec& dry, const Vec& wet) {
    Vec v(N);
    for (int i = 0; i < N; i++) v[i] = wet[i] - dry[i];
    v = Grid::uniform().forward(std::move(v));
    static const double ramp[6] = { 0, 0, 0, 0.15, 0.5, 0.85 };
    for (int t = 0; t < T; t++) {
        std::fill_n(&v[(size_t)t * HOP], LOW, 0.0);
        if (t < 6) for (int i = LOW; i < HOP; i++) v[t * HOP + i] *= ramp[t];
    }
    v = Grid::uniform().inverse(std::move(v));
    for (int i = 0; i < N; i++) v[i] += dry[i];
    return v;
}

static void to_unit(Vec& x) {
    const double e = norm(x);
    if (!std::isfinite(e) || e <= 0) throw std::runtime_error("The treble pass returned silence");
    for (auto& v : x) v /= e;
}

static Vec filament(Nets& nets, bool bridge, const Vec& dry, const Fields& f, Instrument k, uint64_t seed, bool dips) {
    CVec z = sample_pairs(nets, bridge, f, k, seed);
    each_pair([&](int i, int j, int t) { z[i] *= db20(clamp(field(f, t, 40 + j), -100.0, 50.0)); });
    Vec direction = rotation().inverse(z);
    unit_groups(direction, [&f](int t, int j) { return (double)field(f, t, 30 + j); });
    Vec frames(N);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < LOW; i++) frames[t * HOP + i] = field(f, t, i) * level_gain(field(f, t, 8 + LOW_BAND[i]));
        for (int i = 0; i < DETAIL; i++) frames[t * HOP + LOW + i] = direction[t * DETAIL + i] * level_gain(field(f, t, 30 + BAND_OF[i]));
    }
    Vec wet = Grid::uniform().inverse(std::move(frames));
    to_unit(wet);
    wet = guarded(dry, wet);
    if (dips) wet = remove_rings(wet);
    to_unit(wet);
    return wet;
}

// ---- dips.py and ridge.py: damp narrow spurious cymbal tones -----------------------------------

static double rise(double x) { return sq(std::sin(0.5 * PI * clamp(x, 0.0, 1.0))); }

namespace {
constexpr int DW = 4096, DS = DW / 4, DF = N / DS + 1, DB = DW / 2 + 1;
constexpr int RIDGE_FIRST = 47, RIDGE_BINS = 372 - 47, RIDGE_FRAMES = 29, RH = 1024;
using Inventory = std::vector<std::array<int, 6>>; // per bin: events, brief, long, for two offsets

Vec dip_gains(const Vec& power) {
    auto rows = [](Vec a, auto fn) { along_rows(a, DB, fn); return a; };
    const double EPS = 1e-22;
    const Vec fine = rows(power, [](const Vec& r) { return gaussian(r, 1.2); });
    auto wide = [&](const Vec& p) { return rows(p, [](const Vec& r) { Vec y = box(r, 91); for (auto& v : y) v = std::max(v, 0.0); return y; }); };
    const Vec broad = wide(power);
    const size_t n = power.size();
    Vec q(n), lost(n), take(n), after(n), pass(n), recv(n), g(n);
    for (size_t i = 0; i < n; i++) q[i] = std::log((fine[i] + EPS) / (broad[i] + EPS));
    along_columns(q, DB, [](const Vec& c) { return gaussian(c, 2.0); });
    for (size_t i = 0; i < n; i++) {
        pass[i] = std::exp(clamp(0.78 * (q[i] + 0.30), -2.75, 0.0));
        recv[i] = std::exp(-0.5 * sq(q[i] / 0.75));
        lost[i] = power[i] * (1 - pass[i]);
        take[i] = power[i] * pass[i] * recv[i];
    }
    lost = rows(lost, [](const Vec& r) { return gaussian(r, 8.0); });
    take = rows(take, [](const Vec& r) { return gaussian(r, 8.0); });
    for (size_t i = 0; i < n; i++) {
        pass[i] *= 1 + std::min(recv[i] * lost[i] / (take[i] + EPS), 0.48);
        after[i] = power[i] * pass[i];
    }
    const Vec core = rows(power, [](const Vec& r) { return gaussian(r, 5); });
    const Vec after_core = rows(after, [](const Vec& r) { return gaussian(r, 5); }), after_wide = wide(after);
    for (size_t i = 0; i < n; i++) {
        const double hz = (double)(i % DB) * RATE / DW;
        const double band = rise((hz - 1550) / 700) * rise((17200 - hz) / 1700);
        const double wide_ratio = (after_wide[i] + EPS) / (broad[i] + EPS), core_ratio = (after_core[i] + EPS) / (core[i] + EPS);
        const double hot = rise((std::log((core[i] + EPS) / (broad[i] + EPS)) - 0.2) / 0.5);
        const double r = pass[i] * (1 + hot * (clamp(0.95 * wide_ratio / core_ratio, 0.75, 1.0) - 1));
        g[i] = 1 + band * (std::sqrt(r) - 1);
    }
    return g;
}

Inventory ridges(const Vec& wave) {
    static const Vec window = hanning(RH);
    const double scale = norm(wave);
    Inventory table(RIDGE_BINS);
    for (auto& t : table) t.fill(0);
    for (int pass = 0; pass < 2; pass++) {
        const int start = 2560 + pass * RH / 2;
        CVec z(RIDGE_FRAMES * RIDGE_BINS);
        std::vector<char> peaks(z.size());
        for (int r = 0; r < RIDGE_FRAMES; r++) {
            Vec w(RH), p(RIDGE_BINS);
            for (int i = 0; i < RH; i++) w[i] = wave[start + r * RH + i] / scale * window[i];
            const CVec s = rfft(w);
            double total = 0;
            for (int b = 0; b < RIDGE_BINS; b++) {
                z[r * RIDGE_BINS + b] = s[RIDGE_FIRST + b];
                total += p[b] = std::norm(s[RIDGE_FIRST + b]);
            }
            const Vec m = maximum(p, 3), a = box(p, 3), b = box(p, 21);
            for (int i = 0; i < RIDGE_BINS; i++)
                peaks[r * RIDGE_BINS + i] = m[i] == p[i] && p[i] > 0.005 * std::max(total, 0.002) && a[i] * 3 > 0.30 * std::max(b[i] * 21, 1e-10);
        }
        for (int b = 0; b < RIDGE_BINS; b++) {
            Cplx step[RIDGE_FRAMES - 1];
            for (int r = 0; r + 1 < RIDGE_FRAMES; r++) {
                step[r] = z[(r + 1) * RIDGE_BINS + b] * std::conj(z[r * RIDGE_BINS + b]);
                step[r] /= std::max(std::abs(step[r]), 1e-16);
            }
            int run = 0;
            for (int r = 0; r <= RIDGE_FRAMES - 5; r++) {
                bool on = r < RIDGE_FRAMES - 5;
                Cplx sum = 0;
                for (int i = 0; on && i < 6; i++) on = peaks[(r + i) * RIDGE_BINS + b];
                for (int i = 0; on && i < 5; i++) sum += step[r + i];
                if (on && std::abs(sum / 5.0) > 0.85) { run++; continue; }
                if (run) table[b][pass * 3]++, table[b][pass * 3 + (run < 7 ? 1 : 2)]++;
                run = 0;
            }
        }
    }
    return table;
}

std::vector<int> new_rings(const Inventory& a, const Inventory& b) {
    std::vector<int> bins;
    for (int i = 0; i < RIDGE_BINS; i++) {
        bool bad = false;
        for (int p = 0; p < 6; p += 3) bad |= b[i][p] > a[i][p] || b[i][p + 1] > a[i][p + 1] || b[i][p + 2] < a[i][p + 2];
        if (bad) bins.push_back(i);
    }
    return bins;
}
} // namespace

Vec remove_rings(const Vec& raw) {
    const double scale = norm(raw);
    if (!scale) return raw;
    Vec x = raw;
    for (auto& v : x) v /= scale;
    x = treble_part(x);
    Vec bell(DW), power((size_t)DF * DB);
    for (int i = 0; i < DW; i++) bell[i] = 0.5 - 0.5 * std::cos(2 * PI * i / DW);
    std::vector<CVec> z(DF);
    for (int r = 0; r < DF; r++) {
        Vec w(DW);
        for (int i = 0; i < DW; i++) {
            const int at = r * DS + i - DW / 2;
            w[i] = at >= 0 && at < N ? x[at] * bell[i] : 0.0;
        }
        z[r] = rfft(w);
        for (int b = 0; b < DB; b++) power[(size_t)r * DB + b] = std::norm(z[r][b]);
    }
    const Vec g = dip_gains(power);
    for (int r = 0; r < DF; r++)
        for (int b = 0; b < DB; b++) z[r][b] *= g[(size_t)r * DB + b] - 1;

    Vec energy(N);
    for (int i = 0; i < N; i++) energy[i] = x[i] * x[i];
    energy = box(energy, 1024);
    auto edit = [&](const Vec& keep) {
        Vec y(N, 0.0), e(N), limit(N);
        for (int r = 0; r < DF; r++) {
            CVec d = z[r];
            for (int b = 0; b < DB; b++) d[b] *= keep[b];
            const Vec w = irfft(d, DW);
            for (int i = 0; i < DW; i++) {
                const int at = r * DS + i - DW / 2;
                if (at >= 0 && at < N) y[at] += w[i] * bell[i] / 1.5;
            }
        }
        for (int i = 0; i < N; i++) e[i] = y[i] * y[i];
        e = box(e, 1024);
        for (int i = 0; i < N; i++) limit[i] = std::min(1.0, 0.25 * std::sqrt(std::max(energy[i], 0.0) / (std::max(e[i], 0.0) + 1e-22)));
        limit = box(limit, 256);
        for (int i = 0; i < N; i++) y[i] *= rise((i - 3968) / 2048.0) * rise((N - 256 - i) / 1024.0) * limit[i];
        y = treble_part(y);
        for (int i = 0; i < N; i++) y[i] = raw[i] + scale * y[i];
        return y;
    };
    const Inventory before = ridges(raw);
    Vec keep(DB, 1.0), out = edit(keep);
    const std::vector<int> bins = new_rings(before, ridges(out));
    if (bins.empty()) return out;
    // Restore the neighborhoods that gained a ring. Give up if that is not enough.
    for (int b = 0; b < DB; b++) {
        double d = 1e300;
        for (int i : bins) d = std::min(d, std::fabs((double)b * RATE / DW - (i + RIDGE_FIRST) * (double)RATE / RH));
        keep[b] = rise((d - 200) / 200);
    }
    out = edit(keep);
    return new_rings(before, ridges(out)).empty() ? out : raw;
}

// ---- needle.py: learned attack directions ------------------------------------------------------

static Vec needle(Nets& nets, const Vec& dry, const Fields& f, Instrument k, uint64_t seed) {
    constexpr int TOKENS = ATTACK / 4, C = 52;
    Vec low((size_t)T * LOW);
    for (int t = 0; t < T; t++)
        for (int i = 0; i < LOW; i++) low[t * LOW + i] = field(f, t, i) * level_gain(field(f, t, 8 + LOW_BAND[i]));
    low = up_uniform(low);
    VecF c((size_t)TOKENS * C, 0.0f);
    for (int i = 0; i < TOKENS; i++) {
        const int at = 4 * i, t = at / HOP;
        float* r = &c[(size_t)i * C];
        double x[TREBLE_BANDS], neutral = 0;
        for (int j = 0; j < TREBLE_BANDS; j++) neutral += db10(x[j] = clamp(field(f, t, 30 + j), -100.0, 60.0));
        neutral = 10 * std::log10(neutral / TREBLE_BANDS);
        const double micro = clamp(field(f, t, 22 + at / 16 % 8), -100.0, 60.0);
        for (int j = 0; j < TREBLE_BANDS; j++) {
            r[j] = (float)(x[j] / 40);
            r[10 + j] = (float)clamp((x[j] - neutral) / 24, -3.0, 3.0);
        }
        r[20] = (float)(micro / 40);
        r[21] = (float)clamp((micro - neutral) / 20, -3.0, 3.0);
        const double when = (at - 256 + 2) / 128.0;
        r[22] = (float)(when / 14);
        r[23] = (float)std::tanh(when);
        r[24] = (float)std::cos(when * 2 * PI);
        r[25] = (float)std::sin(when * 2 * PI);
        r[26 + i % 4] = 1;
        r[30 + k] = 1;
        const double scale = db20(micro) + 0.002;
        auto past = [&](int s) { return low[std::max(s, 0)]; };
        for (int m = 0; m < 4; m++) {
            const int s = at + m;
            r[36 + m] = (float)(std::asinh(low[s]) / 2);
            r[40 + m] = (float)(std::asinh((low[s] - past(s - 1)) / scale) / 3);
            r[44 + m] = (float)(std::asinh((low[s] - 2 * past(s - 1) + past(s - 2)) / scale) / 3);
            r[48 + m] = (float)(std::asinh((low[s] - past(s - 16)) / scale) / 3);
        }
    }
    const VecF z = nets.needle(torch_randn(seed, ATTACK), c);
    Vec high(z.begin(), z.end());
    for (int i = 0; i < ATTACK; i += 16) {
        const double rms = std::sqrt(dot(&high[i], &high[i], 16) / 16);
        const double g = db20(clamp(field(f, i / HOP, 22 + i / 16 % 8), -100.0, 60.0)) / std::max(rms, 1e-5);
        for (int m = 0; m < 16; m++) high[i + m] *= g;
    }
    const Grid& grid = attack_grid();
    const Vec base = grid.forward(Vec(dry.begin(), dry.begin() + ATTACK));
    Vec v = restore(base, grid.forward(std::move(high)));
    static const double ramp[ATTACK_HOPS] = { 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.85, 0.5, 0.15, 0, 0 };
    for (int i = 0; i < ATTACK; i++) v[i] = base[i] + (v[i] - base[i]) * ramp[i / HOP];
    v = restore(base, v);
    for (int t : { 0, ATTACK_HOPS - 2, ATTACK_HOPS - 1 }) std::copy_n(&base[(size_t)t * HOP], HOP, &v[(size_t)t * HOP]);
    v = grid.inverse(std::move(v));
    Vec out = dry;
    std::copy(v.begin() + 64, v.begin() + ATTACK - 192, out.begin() + 64);
    return out;
}

// ---- resonance.py: the mild cymbal setting, the only one the engine uses -----------------------

static double sinc(double x) { return x == 0 ? 1.0 : std::sin(PI * x) / (PI * x); }

static Vec resonance(const Vec& raw, const Fields& f, uint64_t seed) {
    static constexpr int SIZE = 2048, STEP = 512, ROWS = N / STEP + 1, B = SIZE / 2 + 1, WIDTH = 2, IDS = 2 * WIDTH + 1;
    constexpr double LO = 0.12, HI = 0.91, THRESHOLD = 4.65, BOOST = 1.08, SPREAD = 1.6, EPS = 1e-20, PROTECT = 0.06, DRIFT = 1.4;
    constexpr size_t COUNT = 16;
    const Vec high = treble_part(raw);
    Vec window(SIZE);
    for (int i = 0; i < SIZE; i++) window[i] = 0.5 - 0.5 * std::cos(2 * PI * i / SIZE);
    std::vector<CVec> z(ROWS);
    for (int r = 0; r < ROWS; r++) {
        Vec w(SIZE);
        for (int i = 0; i < SIZE; i++) {
            const int at = r * STEP + i - SIZE / 2;
            w[i] = at >= 0 && at < N ? high[at] * window[i] : 0.0;
        }
        z[r] = rfft(w);
    }
    auto hz_of = [](double bin) { return bin * RATE / SIZE; };
    // Persistent, locally prominent concentrations in the tail.
    Vec scale(ROWS, 0.0), average(B, 0.0), contrast, score(B);
    double loudest = 0;
    for (int r = 4; r < ROWS - 1; r++) {
        for (int b = 0; b < B; b++) scale[r] += std::norm(z[r][b]);
        loudest = std::max(loudest, scale[r]);
    }
    for (int r = 4; r < ROWS - 1; r++)
        for (int b = 0; b < B; b++) average[b] += std::norm(z[r][b]) / (scale[r] + 0.003 * loudest + EPS) / (ROWS - 5);
    contrast = box(average, 31);
    for (int b = 0; b < B; b++) {
        contrast[b] = average[b] / std::max(contrast[b], EPS);
        score[b] = std::pow(average[b], 0.7) * std::sqrt(contrast[b]);
    }
    const Vec top = maximum(score, 11);
    std::vector<int> index, center;
    for (int b = 0; b < B; b++)
        if (hz_of(b) >= 2000 && hz_of(b) <= 16000 && score[b] == top[b] && contrast[b] > 2.25) index.push_back(b);
    std::stable_sort(index.begin(), index.end(), [&](int a, int b) { return score[a] > score[b]; });
    for (int b : index) {
        bool clear = true;
        for (int c : center) clear &= std::abs(b - c) > 5;
        if (clear) center.push_back(b);
        if (center.size() == COUNT) break;
    }
    if (center.empty()) return raw;
    const int n = (int)center.size();
    Vec hz(n);
    for (int c = 0; c < n; c++) {
        double best = -1, at = 0;
        int i = 0;
        for (int j = 0; j < TREBLE_BANDS; j++) {
            for (int t = 0; t < T; t++) {
                const double w = LINE_WIDTHS[j];
                const double line = (i + t * w + (w - 1) * 0.5 + 1024) * RATE / N;
                const double v = std::exp(-0.5 * sq((hz_of(center[c]) - line) / 20)) * db10(clamp(field(f, t, 40 + j), -100.0, 50.0));
                if (v > best) best = v, at = line;
            }
            i += T * LINE_WIDTHS[j];
        }
        hz[c] = clamp(at, hz_of(center[c]) - 25, hz_of(center[c]) + 25);
    }
    NumpyRng rng({ 632871, seed });
    double evidence = 0;
    for (int c = 0; c < std::min(n, 8); c++) evidence += contrast[center[c]] / 8;
    const double amount = LO + (HI - LO) * clamp(0.5 + (evidence - THRESHOLD) / SPREAD, 0.0, 1.0);

    Vec gain((size_t)ROWS * n), total(ROWS, 0.0);
    loudest = 0;
    for (int r = 0; r < ROWS; r++) {
        for (int b = 0; b < B; b++) total[r] += std::norm(z[r][b]);
        loudest = std::max(loudest, total[r]);
    }
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < n; c++) {
            double near = 0;
            for (int i = -2; i <= 2; i++) near += std::norm(z[r][center[c] + i]);
            gain[r * n + c] = near / (total[r] + 0.001 * loudest + EPS);
        }
    along_columns(gain, n, [](const Vec& v) { return gaussian(v, 4); });
    for (auto& v : gain) v = 1 + (BOOST - 1) * clamp(2 - v / PROTECT, 0.0, 1.0);

    Vec angle = rng.normals((size_t)ROWS * n);
    along_columns(angle, n, [](const Vec& v) { return gaussian(v, 3); });
    Vec turn(n);
    for (auto& v : turn) v = rng.uniform(-PI, PI);
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < n; c++) {
            turn[c] += (hz[c] + DRIFT * angle[r * n + c] * 3.25) * 2 * PI * STEP / RATE;
            angle[r * n + c] = turn[c];
        }
    std::vector<CVec> moved = z;
    for (int c = 0; c < n; c++) {
        double main[IDS], length = 0;
        for (int i = 0; i < IDS; i++) {
            const int id = center[c] + i - WIDTH;
            const double s = (hz_of(id) - hz[c]) * SIZE / RATE;
            main[i] = (sinc(s) + 0.5 * (sinc(s - 1) + sinc(s + 1))) * (id % 2 ? -1 : 1);
            length += main[i] * main[i];
        }
        for (auto& v : main) v /= std::sqrt(length);
        // Keep the slow phase of a line that is already there.
        Vec re(ROWS), im(ROWS);
        for (int r = 0; r < ROWS; r++) {
            Cplx base = 0;
            for (int i = 0; i < IDS; i++) base += z[r][center[c] + i - WIDTH] * std::conj(std::polar(1.0, angle[r * n + c]) * main[i]);
            re[r] = base.real();
            im[r] = base.imag();
        }
        re = gaussian(re, 7);
        im = gaussian(im, 7);
        for (int r = 0; r < ROWS; r++) {
            double energy = 0, size = 0;
            Cplx u[IDS];
            for (int i = 0; i < IDS; i++) energy += std::norm(z[r][center[c] + i - WIDTH]);
            energy = std::sqrt(energy);
            const Cplx phase = std::polar(1.0, angle[r * n + c] + std::atan2(im[r], re[r]));
            for (int i = 0; i < IDS; i++) {
                u[i] = phase * main[i] * amount + z[r][center[c] + i - WIDTH] / std::max(energy, EPS) * std::sqrt(1 - amount * amount);
                size += std::norm(u[i]);
            }
            size = std::max(std::sqrt(size), EPS);
            for (int i = 0; i < IDS; i++) moved[r][center[c] + i - WIDTH] = gain[r * n + c] * energy * u[i] / size;
        }
    }
    Vec edited = high, a(N), b(N);
    for (int r = 0; r < ROWS; r++) {
        for (int i = 0; i < B; i++) moved[r][i] -= z[r][i];
        const Vec w = irfft(moved[r], SIZE);
        for (int i = 0; i < SIZE; i++) {
            const int at = r * STEP + i - SIZE / 2;
            if (at >= 0 && at < N) edited[at] += w[i] * window[i] / 1.5;
        }
    }
    for (int i = 0; i < N; i++) a[i] = high[i] * high[i], b[i] = edited[i] * edited[i];
    a = box(a, 2048);
    b = box(b, 2048);
    for (int i = 0; i < N; i++) a[i] = clamp(std::sqrt((std::max(a[i], 0.0) + EPS) / (std::max(b[i], 0.0) + EPS)), 0.65, 1.4);
    a = box(a, 512);
    for (int i = 0; i < N; i++) {
        const double gate = rise((i - 1792) / 1536.0) * rise((N - 1 - i) / 1024.0);
        edited[i] = gate * (edited[i] * a[i] - high[i]);
    }
    edited = treble_part(edited);
    for (int i = 0; i < N; i++) edited[i] += raw[i];
    return edited;
}

// ---- lens.py: two time scales of learned filtering ---------------------------------------------

static Vec lens_filter(Nets& nets, bool slow, const Vec& x, int label) {
    const int n = slow ? 4096 : 1024, h = n / 2, rows = N / h + 1, bins = h + 1;
    Vec bell(n);
    for (int i = 0; i < n; i++) bell[i] = (float)std::sin(PI * (i + 0.5) / n);
    std::vector<CVec> z(rows);
    Vec row(rows, 0.0), col(bins, 0.0);
    for (int r = 0; r < rows; r++) {
        Vec w(n);
        for (int i = 0; i < n; i++) {
            const int at = (r - 1) * h + i;
            w[i] = at >= 0 && at < N ? x[at] * bell[i] : 0.0;
        }
        z[r] = rfft(w, true);
        for (int b = 0; b < bins; b++) {
            const double p = std::norm(z[r][b]);
            row[r] += p / bins;
            col[b] += p / rows;
        }
    }
    const size_t plane = (size_t)rows * bins;
    VecF f(10 * plane);
    std::vector<CVec> u(rows, CVec(bins));
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < bins; b++) {
            const double p = std::norm(z[r][b]);
            u[r][b] = z[r][b] / std::sqrt(p + 1e-7 + 2e-4 * col[b] + 2e-5 * row[r]);
            const Cplx dt = r ? u[r][b] * std::conj(u[r - 1][b]) : 0.0, df = b ? u[r][b] * std::conj(u[r][b - 1]) : 0.0;
            const double lp = 0.5 * std::log(p + 1e-7), lt = 0.5 * std::log(row[r] + 1e-7), lf = 0.5 * std::log(col[b] + 1e-7);
            const double v[10] = { lp * 0.25, (lp - lt) * 0.5, (lp - lf) * 0.5, std::tanh(lp - lt), std::tanh(lp - lf),
                                   dt.real(), dt.imag(), df.real(), df.imag(), -1.0 + 2.0 * b / h };
            for (int c = 0; c < 10; c++) f[c * plane + (size_t)r * bins + b] = (float)v[c];
        }
    const VecF o = nets.lens(slow, f, rows, bins, label);
    Vec y(N, 0.0), scale(rows);
    for (int r = 0; r < rows; r++) scale[r] = std::sqrt(row[r] + 1e-9);
    for (int r = 0; r < rows; r++) {
        CVec v(bins);
        for (int b = 0; b < bins; b++) {
            const size_t at = (size_t)r * bins + b;
            auto c = [&](int i) { return (double)std::tanh(o[i * plane + at]); };
            const Cplx center = std::polar(std::exp(c(0) * 1.30), c(1) * 0.85) - 1.0;
            const Cplx left = r ? z[r - 1][b] / scale[r - 1] : 0.0, right = r + 1 < rows ? z[r + 1][b] / scale[r + 1] : 0.0;
            v[b] = z[r][b] * center + 0.48 * scale[r] * (left * Cplx(c(2), c(3)) + right * Cplx(c(4), c(5)));
        }
        const Vec w = irfft(v, n, true);
        for (int i = 0; i < n; i++) {
            const int at = (r - 1) * h + i;
            if (at >= 0 && at < N) y[at] += w[i] * bell[i];
        }
    }
    return y;
}

static Vec hop_rms(const Vec& x) {
    Vec r(T);
    for (int t = 0; t < T; t++) r[t] = std::sqrt(dot(&x[(size_t)t * HOP], &x[(size_t)t * HOP], HOP) / HOP + 1e-10);
    return r;
}

static Vec protect(const Vec& old, Vec x) { // keep the old energy on a grid independent of the FFT
    const Vec a = hop_rms(old), b = hop_rms(x);
    Vec g(T);
    for (int t = 0; t < T; t++) g[t] = clamp(a[t] / b[t], 0.25, 4.0);
    for (int i = 0; i < N; i++) {
        const double p = clamp((i - 63.5) / HOP, 0.0, T - 1.0);
        const int j = std::min((int)p, T - 2);
        x[i] *= g[j] * (1 - (p - j)) + g[j + 1] * (p - j);
    }
    return x;
}

static Vec lens(Nets& nets, const Vec& wave, const Fields& f, Instrument k, uint64_t seed) {
    const int label = k == CYMBAL;
    const Vec soft = bass_curve(wave, f, label ? 0.82 : 0.50, 512, 1024);
    Vec x = soft;
    if (k == CYMBAL) {
        x = resonance(soft, f, seed);
        for (int i = 0; i < N; i++) x[i] = soft[i] + 0.48 * (x[i] - soft[i]);
    }
    const double scale = std::max(std::sqrt(dot(x, x) / N), 1e-12);
    Vec a = x;
    for (auto& v : a) v /= scale;
    a = treble_part(a);
    for (auto& v : a) v = (float)v;

    Vec v = lens_filter(nets, true, a, label);
    for (int i = 0; i < N; i++) v[i] += a[i];
    // Pull the spectrum toward the predicted lines.
    CVec z = rfft(v, true);
    int at = 1024;
    for (int j = 0; j < TREBLE_BANDS; j++) {
        const int w = LINE_WIDTHS[j];
        Vec p(T), q(T);
        double pm = 0, qm = 0;
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < w; i++) p[t] += std::norm(z[at + t * w + i]) / w;
            pm += p[t] = std::max(p[t], 1e-10);
            qm += q[t] = db10(clamp(field(f, t, 40 + j), -100.0, 50.0));
        }
        for (int t = 0; t < T; t++)
            for (int i = 0; i < w; i++) z[at + t * w + i] *= std::pow(clamp(q[t] / qm / (p[t] / pm), 1.0 / 25, 25.0), 0.41);
        at += T * w;
    }
    v = protect(a, irfft(z, N, true));
    const Vec fast = lens_filter(nets, false, v, label);
    for (int i = 0; i < N; i++) v[i] += fast[i];
    v = protect(a, std::move(v));
    const Vec r = hop_rms(a), u = hop_rms(v);
    for (int i = 0; i < N; i++) v[i] = v[i] * std::min(1.5 * r[i / HOP] / u[i / HOP], 1.0) - a[i];
    v = treble_part(v);
    for (int i = 0; i < N; i++) v[i] = x[i] + scale * v[i];
    return guarded(soft, v);
}

// ---- finish/decode.py --------------------------------------------------------------------------

Vec decode(Nets& nets, Instrument k, uint64_t seed, const Fields& f, Detail detail, bool dips) {
    Vec wave = synthesize(k, f, seed);
    if (detail == Detail::Bridge || detail == Detail::Filament)
        return onset_gate(filament(nets, detail == Detail::Bridge, unit(wave), f, k, seed, dips && k == CYMBAL));
    if (detail == Detail::Lens) wave = lens(nets, wave, f, k, seed);
    else if (k == HAT || k == CYMBAL) wave = bass_curve(wave, f);
    wave = unit(wave);
    if (detail == Detail::Needle) wave = needle(nets, wave, f, k, seed);
    else if (detail == Detail::Micro) wave = apply_micro(wave, f);
    return onset_gate(wave);
}

} // namespace drumform
