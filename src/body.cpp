#include "body.h"
#include "rng.h"
#include "tables_generated.h"

namespace drumform {

const int BAND_CUTS[TREBLE_BANDS + 1] = { 0, 4, 8, 16, 24, 38, 56, 76, 88, 104, 120 };
const int LINE_WIDTHS[TREBLE_BANDS] = { 2, 2, 4, 4, 7, 9, 10, 6, 8, 8 };
const int LOW_BAND[LOW] = { 0, 1, 2, 2, 3, 3, 3, 3 };
const int BAND_OF[DETAIL] = {
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9 };

constexpr int CELL = 16, CELLS = N / CELL;
constexpr int MAP = T * TREBLE_BANDS;

static int band_width(int j) { return BAND_CUTS[j + 1] - BAND_CUTS[j]; }

// Linear interpolation of cell values (centers at 16 i + 7.5) to samples.
static double at_sample(const Vec& cells, int i) {
    const double p = (i - 7.5) / CELL;
    if (p <= 0) return cells.front();
    if (p >= (double)cells.size() - 1) return cells.back();
    const int j = (int)p;
    return cells[j] + (cells[j + 1] - cells[j]) * (p - j);
}

// ---- basis_atlas: refine with the two predicted power maps -------------------------------------

static Vec local_power(const Vec& frames) {
    Vec p(MAP);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < TREBLE_BANDS; j++) {
            const double* v = &frames[(size_t)t * HOP + LOW + BAND_CUTS[j]];
            p[t * TREBLE_BANDS + j] = dot(v, v, band_width(j)) / band_width(j);
        }
    return p;
}

static Vec line_power(const CVec& z) {
    Vec p(MAP);
    for (int j = 0; j < TREBLE_BANDS; j++) {
        const int start = (LOW + BAND_CUTS[j]) * (N / (2 * HOP)), w = LINE_WIDTHS[j];
        for (int t = 0; t < T; t++) {
            double s = 0;
            for (int i = 0; i < w; i++) s += std::norm(z[start + t * w + i]);
            p[t * TREBLE_BANDS + j] = s / w;
        }
    }
    return p;
}

static Vec smooth_time(Vec map, double sigma) {
    along_columns(map, TREBLE_BANDS, [=](const Vec& c) { return gaussian(c, sigma, Edge::Nearest); });
    return map;
}

static Vec color(const Vec& high, const Vec& goal, double strength) {
    CVec z = rfft(high, true);
    Vec observed = line_power(z), target = goal;
    for (auto& v : observed) v = std::max(v, 1e-10);
    for (int j = 0; j < TREBLE_BANDS; j++) {
        double a = 0, b = 0;
        for (int t = 0; t < T; t++) a += observed[t * TREBLE_BANDS + j], b += goal[t * TREBLE_BANDS + j];
        for (int t = 0; t < T; t++) target[t * TREBLE_BANDS + j] *= a / b;
    }
    const Vec u = smooth_time(target, 3), v = smooth_time(observed, 3);
    for (int j = 0; j < TREBLE_BANDS; j++) {
        const int start = (LOW + BAND_CUTS[j]) * (N / (2 * HOP)), w = LINE_WIDTHS[j];
        for (int t = 0; t < T; t++) {
            const int i = t * TREBLE_BANDS + j;
            const double ratio = std::pow(target[i] / observed[i], 0.65) * std::pow(u[i] / v[i], 0.35);
            const double gain = std::pow(clamp(ratio, 1.0 / 16, 16.0), 0.5 * strength);
            for (int b = 0; b < w; b++) z[start + t * w + b] *= gain;
        }
    }
    return irfft(z, N, true);
}

static Vec mass_of(const Vec& power) {
    Vec m(T, 0.0);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < TREBLE_BANDS; j++) m[t] += power[t * TREBLE_BANDS + j] * band_width(j);
    return m;
}

static void scale_rows(Vec& map, const Vec& to) {
    const Vec m = mass_of(map);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < TREBLE_BANDS; j++) map[t * TREBLE_BANDS + j] *= to[t] / m[t];
}

static Vec local_target(const Vec& initial, const Vec& mass, const Vec& goal) {
    Vec target = goal;
    scale_rows(target, mass);
    const Vec a = smooth_time(initial, 8), b = smooth_time(target, 8);
    for (int i = 0; i < MAP; i++) target[i] *= a[i] / b[i];
    scale_rows(target, mass);
    return target;
}

static Vec local(const Vec& high, const Vec& target, const Vec& mass, double strength) {
    Vec frames = Grid::uniform().forward(high);
    Vec observed = local_power(frames);
    for (auto& v : observed) v = std::max(v, 1e-10);
    const Vec m = mass_of(observed);
    for (int t = 0; t < T; t++) {
        double gain[TREBLE_BANDS], total = 0;
        for (int j = 0; j < TREBLE_BANDS; j++) {
            const int i = t * TREBLE_BANDS + j;
            gain[j] = std::pow(clamp(target[i] / observed[i] * (m[t] / mass[t]), 1.0 / 9, 9.0), 0.5 * strength);
            total += observed[i] * gain[j] * gain[j] * band_width(j);
        }
        const double common = std::min(std::sqrt(mass[t] / total), 4.0);
        double* f = &frames[(size_t)t * HOP];
        std::fill(f, f + LOW, 0.0);
        for (int i = 0; i < DETAIL; i++) f[LOW + i] *= gain[BAND_OF[i]] * common;
    }
    return Grid::uniform().inverse(std::move(frames));
}

static Vec envelope(const Vec& high, const Fields& f) {
    Vec target(CELLS), actual(CELLS);
    for (int i = 0; i < CELLS; i++) {
        target[i] = db10(clamp(field(f, i / 8, 22 + i % 8), -100.0, 50.0));
        actual[i] = std::max(dot(&high[i * CELL], &high[i * CELL], CELL) / CELL, 1e-10);
    }
    const Vec a = gaussian(target, 0.5, Edge::Nearest), b = gaussian(actual, 0.5, Edge::Nearest);
    Vec g(CELLS), delta(N);
    for (int i = 0; i < CELLS; i++) {
        const double fine = a[i] / b[i], focus = clamp((2000 - (i * CELL + 7.5)) / 1024, 0.0, 1.0);
        const double gain2 = std::pow(fine, 0.94 * (0.2 + 0.8 * focus));
        g[i] = std::sqrt(std::min(std::min(gain2, 4 * std::pow(fine, 0.65)), 16.0)) - 1;
    }
    for (int i = 0; i < N; i++) delta[i] = high[i] * at_sample(g, i);
    delta = treble_part(delta);
    for (int i = 0; i < N; i++) delta[i] += high[i];
    return delta;
}

static Vec refine(const Member& m, const Vec& raw, const Fields& f) {
    Vec frames = Grid::uniform().forward(raw);
    for (int t = 0; t < T; t++) std::fill_n(&frames[(size_t)t * HOP], LOW, 0.0);
    Vec high = Grid::uniform().inverse(frames), low(N);
    for (int i = 0; i < N; i++) low[i] = raw[i] - high[i];
    const double energy = dot(high, high);
    Vec initial = local_power(frames), times(MAP), lines(MAP);
    for (auto& v : initial) v = std::max(v, 1e-10);
    const Vec mass = mass_of(initial);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < TREBLE_BANDS; j++) {
            times[t * TREBLE_BANDS + j] = db10(clamp(field(f, t, 30 + j), -100.0, 50.0));
            lines[t * TREBLE_BANDS + j] = db10(clamp(field(f, t, 40 + j), -100.0, 50.0));
        }
    Vec target = local_target(initial, mass, times);
    // Hops that are native 128-sample blocks already carry their own local shape.
    int start = 0;
    for (int w : m.grid.widths) {
        if (w == HOP) std::copy_n(&initial[start / HOP * TREBLE_BANDS], TREBLE_BANDS, &target[start / HOP * TREBLE_BANDS]);
        start += w;
    }
    for (int i = 0; i < 2; i++) high = local(color(high, lines, 0.7), target, mass, 0.53);
    high = envelope(high, f);
    const double g = std::min(std::sqrt(energy / std::max(dot(high, high), 1e-20)), 4.0);
    for (int i = 0; i < N; i++) low[i] += high[i] * g;
    return low;
}

// ---- basis_timing.project: follow the predicted treble decay in the long blocks ----------------

static Vec time_decay(const Member& m, const Vec& raw, const Fields& f) {
    int start = 0;
    for (size_t b = 0; b < m.grid.widths.size(); start += m.grid.widths[b++])
        if (m.grid.widths[b] >= 4096) {
            start -= m.grid.widths[b - 1] / 2;
            break;
        }
    const Vec high = treble_part(raw);
    Vec target(T), observed(T), g(T), delta(N);
    for (int t = 0; t < T; t++) {
        double a = 0, b = 0;
        for (int c = 0; c < 8; c++) {
            a += db10(clamp(field(f, t, 22 + c), -100.0, 50.0));
            const double* v = &high[(size_t)t * HOP + c * CELL];
            b += std::max(dot(v, v, CELL) / CELL, 1e-10);
        }
        target[t] = a / 8;
        observed[t] = b / 8;
    }
    target = box(target, 3, Edge::Nearest);
    observed = box(observed, 3, Edge::Nearest);
    for (int t = 0; t < T; t++)
        g[t] = std::min(std::sqrt(std::max(target[t], 1e-10) / std::max(observed[t], 1e-10)), 4.0) - 1;
    for (int i = 0; i < N; i++) {
        const double ramp = start == 0 ? 1.0 : sq(std::sin(0.5 * PI * clamp((double)(i - start) / (2 * HOP), 0.0, 1.0)));
        const double p = clamp((i - 63.5) / HOP, 0.0, T - 1.0);
        const int j = std::min((int)p, T - 2);
        delta[i] = high[i] * ramp * (g[j] + (g[j + 1] - g[j]) * (p - j));
    }
    delta = treble_part(delta);
    for (int i = 0; i < N; i++) delta[i] += raw[i];
    return delta;
}

// ---- decode: seeded treble directions ----------------------------------------------------------

static Vec low_frames(const Fields& f) {
    Vec u((size_t)T * LOW);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < LOW; k++) u[t * LOW + k] = (double)field(f, t, k) * level_gain(field(f, t, 8 + LOW_BAND[k]));
    return u;
}

Vec synthesize(Instrument k, const Fields& f, uint64_t seed) {
    const Member& m = Member::get(k);
    auto band = [&f](int t, int j) { return (double)field(f, t, 12 + j); };
    const Vec bass = low_frames(f);

    // The part of a smooth bass signal that the bass coefficients miss.
    Vec low = dct2(up_uniform(bass));
    for (int i = 0; i < N; i++)
        low[i] *= 0.5 + 0.5 * std::cos(PI * clamp(((double)i * RATE / (2.0 * N) - 1220) / 260, 0.0, 1.0));
    const Vec inferred = m.forward(dct3(low));

    // Seeded noise with the predicted spectrum and envelope.
    Vec noise = NumpyRng({ seed }).normals(N), lines(MAP), profile(CELLS);
    for (int i = 0; i < MAP; i++) lines[i] = db10(clamp(field(f, i / TREBLE_BANDS, 40 + i % TREBLE_BANDS), -100.0, 50.0));
    for (int i = 0; i < CELLS; i++) profile[i] = db10(clamp(field(f, i / 8, 22 + i % 8), -100.0, 50.0));
    noise = color(noise, lines, 0.7);
    profile = gaussian(profile, 2, Edge::Nearest);
    for (auto& v : profile) v = std::sqrt(v);
    for (int i = 0; i < N; i++) noise[i] *= at_sample(profile, i);
    const Vec tokens = m.forward(noise);
    Vec detail((size_t)T * DETAIL);
    for (int t = 0; t < T; t++) std::copy_n(&tokens[(size_t)t * HOP + LOW], DETAIL, &detail[(size_t)t * DETAIL]);
    unit_groups(detail, band);

    for (int t = 0; t < T; t++)
        for (int j = 0; j < TREBLE_BANDS; j++) {
            const double *v = &inferred[(size_t)t * HOP + LOW + BAND_CUTS[j]], g = level_gain(band(t, j));
            double* d = &detail[(size_t)t * DETAIL + BAND_CUTS[j]];
            const int n = band_width(j);
            const double rms = std::sqrt(dot(v, v, n) / n) / g, share = std::min(1.0, rms);
            for (int i = 0; i < n; i++)
                d[i] = d[i] * std::sqrt(1 - share * share) + v[i] / g / std::max(rms, 1e-15) * share;
        }
    unit_groups(detail, band);

    Vec out(N);
    for (int t = 0; t < T; t++) {
        std::copy_n(&bass[(size_t)t * LOW], LOW, &out[(size_t)t * HOP]);
        for (int i = 0; i < DETAIL; i++) out[(size_t)t * HOP + LOW + i] = detail[(size_t)t * DETAIL + i] * level_gain(band(t, BAND_OF[i]));
    }
    Vec raw = m.inverse(out);
    if (m.long_blocks()) raw = time_decay(m, raw, f);
    return refine(m, raw, f);
}

// ---- bass: the low spectrum of hats and cymbals ------------------------------------------------

static Vec low_cells(const CVec& z) {
    Vec p(256, 0.0);
    for (int i = 0; i < 1024; i++) p[i / 4] += std::norm(z[i]);
    return p;
}

Vec bass_curve(const Vec& wave, const Fields& f, double amount, int protect, int fade) {
    const Vec low = bass_part(wave);
    double top = -1e300, old_sum = 0, goal_sum = 0;
    for (int i = 56; i < 256; i++) top = std::max(top, (double)field(f, i, 50));
    Vec goal(256, 0.0);
    const Vec old = low_cells(rfft(low, true));
    for (int i = 56; i < 256; i++) {
        goal[i] = db10(clamp(field(f, i, 50) - top, -200.0, 0.0));
        goal_sum += goal[i];
        old_sum += old[i];
    }
    for (auto& v : goal) v = v / std::max(goal_sum, 1e-20) * old_sum;
    auto env = [](const Vec& w) {
        Vec p(T);
        for (int t = 0; t < T; t++) p[t] = dot(&w[(size_t)t * HOP], &w[(size_t)t * HOP], HOP);
        p = box(p, 9);
        for (auto& v : p) v = std::max(v, 1e-20);
        return p;
    };
    const Vec before = env(low);
    Vec w = low;
    for (int pass = 0; pass < 2; pass++) {
        CVec z = rfft(w, true);
        const Vec p = low_cells(z);
        for (int i = 224; i < 1024; i++) z[i] *= std::sqrt(goal[i / 4] / std::max(p[i / 4], 1e-20));
        w = irfft(z, N, true);
        const Vec now = env(w);
        for (int i = 0; i < N; i++) w[i] *= std::sqrt(before[i / HOP] / now[i / HOP]);
        w = bass_part(w);
    }
    const double g = norm(low) / std::max(norm(w), 1e-12);
    for (int i = 0; i < N; i++) w[i] = w[i] * g - low[i];
    if (protect || fade) {
        Vec u = low_uniform(w);
        for (int t = 0; t < T; t++) {
            const double start = t * HOP - HOP / 2;
            double a = start >= protect;
            if (fade) a *= sq(std::sin(PI / 2 * clamp((start - protect) / fade, 0.0, 1.0)));
            for (int k = 0; k < LOW; k++) u[t * LOW + k] *= a;
        }
        w = up_uniform(u);
    }
    for (int i = 0; i < N; i++) w[i] = wave[i] + amount * w[i];
    return w;
}

Vec unit(const Vec& wave) {
    const double e = dot(wave, wave);
    if (!std::isfinite(e) || e <= 1e-12) throw std::runtime_error("The generator returned a silent or invalid waveform");
    const double g = std::sqrt(e);
    Vec x(wave.size());
    for (size_t i = 0; i < x.size(); i++) x[i] = (float)(wave[i] / g);
    return x;
}

// ---- attack: 16-sample envelope in the first hops ----------------------------------------------

const Grid& attack_grid() {
    static const Grid g(std::vector<int>(ATTACK_HOPS, HOP));
    return g;
}

Vec restore(const Vec& base, const Vec& proposed) {
    Vec out = base;
    for (size_t t = 0; t < base.size() / HOP; t++)
        for (int j = 0; j < TREBLE_BANDS; j++) {
            const size_t at = t * HOP + LOW + BAND_CUTS[j];
            const int n = band_width(j);
            const double r = std::sqrt(dot(&proposed[at], &proposed[at], n));
            if (r <= 1e-20) continue;
            const double g = std::sqrt(dot(&base[at], &base[at], n)) / std::max(r, 1e-30);
            for (int i = 0; i < n; i++) out[at + i] = proposed[at + i] * g;
        }
    return out;
}

Vec apply_micro(const Vec& wave, const Fields& f) {
    const int cells = ATTACK / CELL, keep = (ATTACK_HOPS - 2) * HOP;
    Vec x = wave;
    const double rms = std::sqrt(dot(x, x) / N);
    const Grid& grid = attack_grid();
    const Vec base = grid.forward(Vec(x.begin(), x.begin() + ATTACK));
    Vec hi = base, gain(cells);
    for (int t = 0; t < ATTACK_HOPS; t++) std::fill_n(&hi[(size_t)t * HOP], LOW, 0.0);
    Vec w = grid.inverse(std::move(hi));
    for (int i = 0; i < cells; i++) {
        const double goal = db20(clamp(field(f, i / 8, 22 + i % 8), -100.0, 50.0)) * rms;
        const double obs = std::sqrt(dot(&w[i * CELL], &w[i * CELL], CELL) / CELL);
        gain[i] = clamp(goal / std::max(obs, std::max(1e-5 * rms, 1e-30)), 0.25, 4.0);
    }
    for (int i = 0; i < ATTACK; i++) w[i] *= at_sample(gain, i);
    Vec current = restore(base, grid.forward(std::move(w)));
    std::copy(base.begin() + keep, base.end(), current.begin() + keep);
    static const double tail[5] = { 0.85, 0.5, 0.15, 0, 0 };
    for (int i = 0; i < ATTACK; i++) {
        const int t = i / HOP;
        const double mix = t >= ATTACK_HOPS - 5 ? tail[t - (ATTACK_HOPS - 5)] : 1.0;
        current[i] = base[i] + (current[i] - base[i]) * mix;
    }
    current = restore(base, current);
    std::copy(base.begin() + keep, base.end(), current.begin() + keep);
    current = grid.inverse(std::move(current));
    for (int i = 0; i < ATTACK - 192; i++) x[i] = current[i];
    return x;
}

// ---- boundary_hit.gate: fade the pre-roll when that leaves the strike intact -------------------

Vec onset_gate(const Vec& w) {
    constexpr int END = PREROLL + 16, WINDOW = PREROLL + 1024, FADES = 7;
    static const int from[FADES] = { -8, -12, -16, -20, -24, -48, -96 }, to[FADES] = { 16, 12, 8, 4, 0, 0, 0 };
    double top = 0, before = 0, after = 0;
    for (int i = 0; i < N; i++) {
        const double a = std::fabs(w[i]);
        top = std::max(top, a);
        if (i < PREROLL) before = std::max(before, a);
        else if (i < WINDOW) after = std::max(after, a);
    }
    if (before <= 0.02 * top || before > 0.5 * after) return w;

    struct Check { double jump, first, pre, head, early, attack, moved; };
    Vec out = w, ref;
    Check base{};
    for (int k = -1; k < FADES; k++) {
        Vec head(w.begin(), w.begin() + WINDOW);
        if (k >= 0)
            for (int i = 0; i < END; i++) {
                const double t = clamp((double)(i - PREROLL - from[k]) / (to[k] - from[k]), 0.0, 1.0);
                head[i] = w[i] * (t * t * t * (10 + t * (-15 + 6 * t)));
            }
        Vec x = head;
        for (auto& v : x) v /= top;
        const Vec y = sosfilt(tables::sos_boundary, 4, x);
        Check c{};
        for (int i = 0; i < END; i++) c.jump = std::max(c.jump, std::fabs(x[i] - (i ? x[i - 1] : 0.0)));
        c.first = std::fabs(x[PREROLL] - x[PREROLL - 1]);
        c.pre = dot(y.data(), y.data(), PREROLL);
        c.head = dot(&x[PREROLL], &x[PREROLL], 44);
        c.early = dot(&y[PREROLL], &y[PREROLL], 44);
        c.attack = dot(&y[PREROLL], &y[PREROLL], WINDOW - PREROLL);
        if (k < 0) {
            base = c;
            ref = y;
            continue;
        }
        for (int i = PREROLL; i < WINDOW; i++) c.moved += sq(y[i] - ref[i]);
        auto stable = [](double e, double e0, double db) { return e >= e0 / db10(db) && e <= e0 * db10(db); };
        if (c.jump <= base.jump + 0.01 && c.first <= base.first + 0.01 && c.pre < base.pre &&
            stable(c.head, base.head, 1) && stable(c.early, base.early, 1) && stable(c.attack, base.attack, 0.5) &&
            c.moved <= 0.063 * base.attack) {
            std::copy(head.begin(), head.begin() + END, out.begin());
            return out;
        }
    }
    return out;
}

// ---- controls.analyze --------------------------------------------------------------------------

std::array<float, 12> analyze(const Vec& in) {
    const Vec x(in.begin(), in.begin() + std::min<size_t>(in.size(), FRAMES));
    auto db = [](double v) { return 10 * std::log10(std::max(v, 1e-14)); };
    double total = 0, top = 0;
    for (double v : x) total += 2 * v * v, top = std::max(top, std::fabs(v));
    total = std::max(total, 1e-18);
    double times[3], sum = 0;
    const double marks[3] = { 0.1 * total, 0.5 * total, 0.95 * total };
    size_t i = 0;
    for (int m = 0; m < 3; m++) {
        for (; i < x.size(); i++) {
            const double next = sum + 2 * x[i] * x[i];
            if (next >= marks[m]) break;
            sum = next;
        }
        times[m] = std::max(1.0, ((double)i - PREROLL) / 44.1);
    }
    const double crest = db(top * top / (total / ((double)x.size() * 2)));
    Vec pad(23000 + 882, 0.0), pooled(442, 0.0);
    std::copy_n(x.begin(), std::min<size_t>(x.size(), 23000), pad.begin() + 441);
    for (int c = 0; c < 100; c++) {
        const int at = (int)std::nearbyint(c * RATE * 0.005);
        Vec w(882);
        for (int k = 0; k < 882; k++) w[k] = pad[at + k] * (0.5 - 0.5 * std::cos(2 * PI * k / 882));
        const CVec z = rfft(w);
        for (int k = 0; k < 442; k++) pooled[k] += 2 * std::norm(z[k]);
    }
    auto sum_of = [&pooled](int a, int b) { double s = 0; for (int k = a; k < b; k++) s += pooled[k]; return s; };
    auto peaks = [&](int a, int b) {
        double m = 0;
        for (int k = a; k < b; k += 20) m += *std::max_element(&pooled[k], &pooled[k] + 20);
        return 100 * m / std::max(1e-12, sum_of(a, b));
    };
    const double floor = std::max(sum_of(0, 442) * 1e-7, 1e-18);
    const double a = sum_of(0, 4) + floor, b = sum_of(4, 20) + floor, c = sum_of(20, 40) + floor;
    const double d = sum_of(40, 160) + floor, e = sum_of(160, 320) + floor;
    const CVec lo = rfft(Vec(x.begin(), x.begin() + 8192));
    int best = 6;
    for (int k = 6; k < 279; k++) if (std::norm(lo[k]) > std::norm(lo[best])) best = k;
    return { (float)std::log2(times[0]), (float)std::log2(times[1]), (float)std::log2(times[2]), (float)db(0.0002),
             (float)db(a / (b + c + d + e)), (float)db(b / (c + d)), (float)db(d / (b + c)), (float)db(e / d),
             (float)std::log2(std::max(peaks(160, 320), 1.0)), (float)std::log2((double)best * RATE / 8192),
             (float)std::log2(std::max(1.0, peaks(20, 160))), (float)crest };
}

} // namespace drumform
