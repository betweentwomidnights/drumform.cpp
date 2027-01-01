#include "finish.h"
#include "rng.h"
#include "tables_generated.h"

namespace drumform {

// Squared cosine from 1 to 0 over the last n samples before `end`.
static void fade_out(Vec& x, size_t end, size_t n) {
    for (size_t i = 0; i < n; i++) x[end - n + i] *= sq(std::cos(0.5 * PI * (double)i / (double)(n - 1)));
}

static Vec power_of(const CVec& z) {
    Vec p(z.size());
    for (size_t i = 0; i < p.size(); i++) p[i] = std::norm(z[i]);
    return p;
}

// Mean of a spectrum's values `d` bins above and below, with the full FFT's wrap.
static Vec beside(const Vec& p, int d) {
    const int n = (int)p.size(), m = 2 * (n - 1);
    Vec y(n);
    for (int i = 0; i < n; i++) y[i] = (p[std::abs(i - d)] + p[i + d < n ? i + d : m - i - d]) / 2;
    return y;
}

// Gaussian noise of a given power spectrum.
static Vec colored(const Vec& power, NumpyRng& rng, size_t n) {
    CVec z = rfft(rng.normals(n));
    for (size_t i = 0; i < z.size(); i++) z[i] *= std::sqrt(power[i]);
    return irfft(z, n);
}

static CVec flat(const Vec& p) { return CVec(p.begin(), p.end()); }

// ---- texture.py: a stationary continuation conditioned on the past -----------------------------

namespace texture {
constexpr double EPS = 1e-24;
constexpr int HOP = 4096, MEMORY = 1536, HISTORY = 16384, FFT = 131072, BLEND = 1024, DURATION = FRAMES - N;

static double fade(int i) { return 0.5 + 0.5 * std::cos(PI * i / (BLEND - 1)); }

static Vec conditional(const Vec& x, uint64_t seed, double past_variance = 0) { // empty when there is no tail to extend
    const double total = dot(x, x);
    if (total <= EPS || dot(&x[N - 1024], &x[N - 1024], 1024) < 1e-6 * total) return {};
    double cells[6], levels[6];
    for (int i = 0; i < 6; i++) {
        const double* c = &x[N - (6 - i) * HOP];
        cells[i] = dot(c, c, HOP) / HOP;
        levels[i] = 10 * std::log10(std::max(cells[i], EPS));
    }
    double slope = median({ levels[2] - levels[0], levels[3] - levels[1], levels[4] - levels[2], levels[5] - levels[3] }) * RATE / (2 * HOP);
    slope = clamp(0.9 * slope - 1.5, -90, -4);
    const auto gain = [&](double t) { return std::sqrt(cells[5]) * std::pow(10.0, slope * (t + HOP / 2) / (20.0 * RATE)); };
    Vec recent(HISTORY);
    for (int i = 0; i < HISTORY; i++) recent[i] = x[N - HISTORY + i] / std::max(gain(i - HISTORY), EPS);
    Vec history = recent;
    for (int i = 0; i < BLEND; i++) {
        history[i] *= fade(BLEND - 1 - i);
        history[HISTORY - BLEND + i] *= fade(i);
    }
    // Regularize near each frequency. A flat floor would add hiss.
    Vec prior = power_of(rfft(history, FFT));
    const double scale = std::max(EPS, dot(history, history));
    for (auto& v : prior) v /= scale;
    const Vec smooth = beside(prior, 31);
    for (size_t i = 0; i < prior.size(); i++) prior[i] = (0.98 * prior[i] + 0.02 * smooth[i]) * (1 - 1e-8) + 1e-8;
    Vec cov = irfft(flat(prior), FFT);
    cov.resize(HISTORY);
    NumpyRng rng({ 584624, seed });
    const Vec noise = colored(prior, rng, FFT);
    Vec past(cov.begin(), cov.begin() + MEMORY), error(MEMORY);
    for (int i = 0; i < MEMORY; i++) error[i] = recent[HISTORY - MEMORY + i] - noise[i];
    if (past_variance > 0) {
        const double var = past_variance * past[0];
        past[0] += var;
        for (auto& v : error) v -= std::sqrt(var) * rng.normal();
    }
    const Vec correction = fftconvolve(solve_toeplitz(past, error), cov);
    Vec y(DURATION);
    for (int i = 0; i < DURATION; i++) {
        y[i] = noise[MEMORY + i] + (MEMORY + i < (int)correction.size() ? correction[MEMORY + i] : 0.0);
        y[i] *= gain(i);
    }
    return y;
}
} // namespace texture

// ---- continuation.py: shape the texture to a predicted decay -----------------------------------

namespace tail {
constexpr int HOP = 1024, PAST = 32, FUTURE = 55, DIM = 25, DURATION = FRAMES - N, SOUND = 4 * HOP, DRAWS = 5;
const int BINS[DIM] = { 0, 1, 2, 3, 4, 6, 8, 10, 14, 20, 28, 40, 56, 80, 112, 144, 192, 256, 320, 400, 480, 592, 720, 864, HOP };

static Vec powers(const Vec& x) { // dB rows: total, then 24 bands
    const int rows = (int)x.size() / HOP;
    Vec out((size_t)rows * DIM);
    for (int r = 0; r < rows; r++) {
        const Vec f = dct2(Vec(x.begin() + r * HOP, x.begin() + (r + 1) * HOP));
        double* p = &out[(size_t)r * DIM];
        for (int b = 1; b < DIM; b++) {
            p[b] = dot(&f[BINS[b - 1]], &f[BINS[b - 1]], BINS[b] - BINS[b - 1]) / HOP;
            p[0] += p[b];
        }
        for (int b = 0; b < DIM; b++) p[b] = 10 * std::log10(std::max(p[b], 1e-20));
    }
    return out;
}
static Vec table(Vec x) { // with the padded last cell held
    x.resize((size_t)FUTURE * HOP, 0.0);
    Vec t = powers(x);
    std::copy_n(&t[(FUTURE - 2) * DIM], DIM, &t[(FUTURE - 1) * DIM]);
    return t;
}

static Vec forecast(Nets& nets, const Vec& prefix, Instrument k, uint64_t seed) {
    const Vec past = powers(prefix);
    double anchor = 0;
    for (int r = PAST - 4; r < PAST; r++) anchor += db10((float)past[r * DIM]) / 4;
    anchor = 10 * std::log10(std::max(anchor, 1e-20));
    VecF cells((size_t)PAST * (DIM + 1), 1.0f), noise;
    for (int r = 0; r < PAST; r++)
        for (int b = 0; b < DIM; b++) cells[r * (DIM + 1) + b] = (float)((clamp(past[r * DIM + b] - anchor, -84, 36) + 42) / 27);
    for (int i = 0; i < DRAWS; i++) {
        NumpyRng rng({ 93204, seed * 31 + i });
        for (int j = 0; j < FUTURE * DIM; j++) noise.push_back(rng.normal_f());
    }
    const VecF z = nets.tail(k, std::move(noise), cells, DRAWS);
    Vec target((size_t)FUTURE * DIM);
    for (size_t i = 0; i < target.size(); i++) {
        Vec v(DRAWS);
        for (int j = 0; j < DRAWS; j++) v[j] = clamp(z[j * target.size() + i] * 27.0 - 42, -84, 36) + anchor;
        target[i] = median(v);
    }
    return target;
}

static Vec recolor(const Vec& raw, const Vec& adjustment) { // overlap-add real gains, FUTURE x 24 dB
    const int pad = 3 * HOP, length = (FUTURE + 6) * HOP, frames = FUTURE + 3;
    Vec x(length), window(SOUND);
    for (int i = 0; i < length; i++) {
        int j = i - pad;
        if (j < 0) j = -j;
        if (j >= DURATION) j = 2 * (DURATION - 1) - j;
        x[i] = raw[j];
    }
    for (int i = 0; i < SOUND; i++) window[i] = sq(std::sin((i + 0.5) * PI / SOUND));
    Vec y = x;
    for (int r = 0; r < frames; r++) {
        Vec w(SOUND);
        for (int i = 0; i < SOUND; i++) w[i] = x[r * HOP + i] * window[i];
        CVec z = rfft(w);
        const int a = std::min(std::max(r - 2, 0), FUTURE - 1), b = std::min(std::max(r - 1, 0), FUTURE - 1);
        for (int i = 0, band = 0; i <= SOUND / 2; i++) {
            while (band < DIM - 2 && i >= 2 * BINS[band + 1]) band++;
            z[i] *= db20(0.5 * (adjustment[a * (DIM - 1) + band] + adjustment[b * (DIM - 1) + band])) - 1;
        }
        w = irfft(z, SOUND);
        for (int i = 0; i < SOUND; i++) y[r * HOP + i] += w[i] * window[i] / 1.5;
    }
    return Vec(y.begin() + pad, y.begin() + pad + DURATION);
}

static Vec reshape(const Vec& prefix, const Vec& raw, Vec z) {
    const Vec original = table(raw);
    std::copy_n(&z[(FUTURE - 2) * DIM], DIM, &z[(FUTURE - 1) * DIM]);
    Vec tilt((size_t)FUTURE * (DIM - 1));
    for (int r = 0; r < FUTURE; r++)
        for (int b = 1; b < DIM; b++) tilt[r * (DIM - 1) + b - 1] = z[r * DIM + b] - z[r * DIM] - original[r * DIM + b] + original[r * DIM];
    along_columns(tilt, DIM - 1, [](const Vec& v) { return gaussian(v, 2.0, Edge::Nearest); });
    for (auto& v : tilt) v = 0.7 * clamp(v, -15, 9); // never turn an empty band into a whistle
    Vec shaped = recolor(raw, tilt);
    const Vec actual = table(shaped);
    const double anchor = 10 * std::log10(std::max(1e-20, dot(&prefix[N - 4 * HOP], &prefix[N - 4 * HOP], 4 * HOP) / (4 * HOP)));
    Vec diff(FUTURE), centers(FUTURE);
    for (int r = 0; r < FUTURE; r++) {
        diff[r] = std::min(z[r * DIM], anchor + 3.0) - actual[r * DIM];
        centers[r] = HOP * (r + 0.5) - 0.5;
    }
    diff = gaussian(diff, 1.15, Edge::Nearest);
    for (auto& v : diff) v = clamp(v, -60, 42);
    for (int i = 0; i < DURATION; i++) {
        shaped[i] *= db20(interp(i, centers.data(), diff.data(), FUTURE));
        if (i < 2 * HOP) shaped[i] = raw[i] + (0.5 - 0.5 * std::cos(PI * i / (2 * HOP - 1))) * (shaped[i] - raw[i]);
    }
    return shaped;
}

static double join_gain(const Vec& prefix, const Vec& source) {
    const auto peaks = [](const double* x, int n, double* out) {
        const int sizes[3] = { 1, 64, 256 };
        for (int s = 0; s < 3; s++) {
            out[s] = 0;
            for (int i = 0; i + sizes[s] <= n; i += sizes[s]) out[s] = std::max(out[s], dot(x + i, x + i, sizes[s]) / sizes[s]);
        }
    };
    double a[3], b[3], worst = 0;
    peaks(&prefix[N - 2048], 2048, a);
    peaks(&source[0], 1024, b);
    for (int s = 0; s < 3; s++) worst = std::max(worst, b[s] / std::max(a[s], texture::EPS));
    return worst;
}

static void guard(Vec& y) { // bound the slope at the join
    double rms = 0;
    for (int i = N - 1023; i < N; i++) rms += sq(y[i] - y[i - 1]) / 1023;
    rms = std::sqrt(rms);
    bool any = false;
    for (int i = N; i < N + 32; i++) any |= y[i] != 0;
    if (!rms || !any) return;
    double v[33], budget[32], q[33] = { 0 }, sum = 0;
    std::copy_n(&y[N - 1], 33, v);
    bool fine = true;
    for (int i = 0; i < 32; i++) {
        budget[i] = rms * (i <= 7 ? 3.25 : 3.25 + (10 - 3.25) * (i - 7) / 24.0);
        fine &= std::fabs(v[i + 1] - v[i]) <= budget[i];
        sum += budget[i];
    }
    if (fine) return;
    const double scale = std::max(1.0, std::fabs(v[32] - v[0]) / sum);
    for (int i = 0; i < 32; i++) q[i + 1] = q[i] + budget[i] * scale;
    for (int i = 1; i < 32; i++) {
        double low = -1e300, high = 1e300;
        for (int j = 0; j < 33; j++) {
            low = std::max(low, v[j] - std::fabs(q[i] - q[j]));
            high = std::min(high, v[j] + std::fabs(q[i] - q[j]));
        }
        const double floor = std::max(v[0] - q[i], v[32] - (q[32] - q[i])), ceil = std::min(v[0] + q[i], v[32] + (q[32] - q[i]));
        y[N - 1 + i] = std::min(std::max((low + high) * 0.5, floor), ceil);
    }
}
} // namespace tail

Vec complete(Nets& nets, const Vec& prefix, Instrument k, uint64_t seed) {
    Vec out = prefix;
    Vec source = texture::conditional(prefix, seed);
    if (!source.empty()) {
        if (k == CYMBAL) {
            const double cost = tail::join_gain(prefix, source);
            if (cost >= std::pow(10.0, 0.6)) {
                Vec other = texture::conditional(prefix, seed, 1e-4);
                if (tail::join_gain(prefix, other) < cost) source = std::move(other);
            }
        }
        source = tail::reshape(prefix, source, tail::forecast(nets, prefix, k, seed));
        out.insert(out.end(), source.begin(), source.end());
    }
    out.resize(FRAMES, 0.0);
    for (int i = 0; i < 1024; i++) out[FRAMES - 1024 + i] *= texture::fade(i);
    tail::guard(out);
    return out;
}

// ---- cymbal.py and motion.py: two to six seconds -----------------------------------------------

namespace cymbal {
constexpr int MAX = RATE * 6, HOP = RATE / 10, CUT = FRAMES - HOP / 2, PAST = 19, BANDS = 11, COLS = BANDS + 1;
constexpr int HISTORY = 5 * HOP, LENGTH = MAX - CUT, FFT = 262144, MEMORY = 1536, TIMES = 82;
const int EDGES[BANDS + 1] = { 0, 400, 900, 1600, 2400, 3600, 5200, 7200, 9600, 12800, 16500, RATE / 2 };

static double db(double p) { return 10 * std::log10(std::max(p, 1e-28)); }
static double at(int i) { return (double)LENGTH / RATE * i / (TIMES - 1); }

static Vec table(const Vec& x) { // dB in PAST cells of 100 ms: total, then bands
    Vec out(PAST * COLS);
    for (int r = 0; r < PAST; r++) {
        Vec w(HOP);
        for (int i = 0; i < HOP; i++) w[i] = x[HOP / 2 + r * HOP + i] * std::sin(PI * (i + 0.5) / HOP);
        Vec p = power_of(rfft(w));
        p[0] *= 0.5;
        p[HOP / 2] *= 0.5;
        double total = 0;
        for (int b = 0; b < BANDS; b++) {
            double s = 0;
            for (int i = EDGES[b] / 10; i < (b + 1 < BANDS ? EDGES[b + 1] / 10 : HOP / 2 + 1); i++) s += p[i];
            total += s *= 4.0 / ((double)HOP * HOP);
            out[r * COLS + 1 + b] = db(s);
        }
        out[r * COLS] = db(total);
    }
    return out;
}

static std::array<double, COLS> slope(const Vec& cells, int n) { // dB per second over the last n cells
    std::array<double, COLS> s{};
    double length = 0;
    for (int i = 0; i < n; i++) {
        const double t = (i - (n - 1) / 2.0) * 0.1;
        length += t * t;
        for (int c = 0; c < COLS; c++) s[c] += t * cells[(PAST - n + i) * COLS + c];
    }
    for (auto& v : s) v /= length;
    return s;
}

struct Decay { double full; Vec levels; int frames; }; // levels: TIMES x BANDS dB

static Decay decay(const Vec& x) {
    Vec a = table(x);
    double top = -1e300;
    for (int r = 0; r < PAST; r++) top = std::max(top, a[r * COLS]);
    for (auto& v : a) v = clamp(v - top, -110, 0);
    std::array<double, COLS> s = slope(a, 10), end{};
    const auto late = slope(a, 5);
    for (int c = 0; c < COLS; c++) {
        s[c] = 0.8 * s[c] + 0.2 * late[c];
        for (int r = PAST - 3; r < PAST; r++) end[c] += a[r * COLS + c] / 3;
        end[c] += s[c] * 0.15;
    }
    Decay d;
    d.full = clamp(s[0] * 0.9 - 1.5, -70, -4);
    double bands[BANDS], weights[BANDS], sum = 0;
    const double loud = *std::max_element(end.begin() + 1, end.end()), last = a[(PAST - 1) * COLS];
    for (int b = 0; b < BANDS; b++) {
        bands[b] = clamp(0.85 * s[b + 1] + 0.15 * s[0], -54, -3);
        sum += weights[b] = db10(end[b + 1] - loud);
    }
    const double level = clamp(end[0], last - 5, last + 1.5);
    Vec times(TIMES), fall(TIMES);
    d.levels.resize(TIMES * BANDS);
    for (int i = 0; i < TIMES; i++) {
        double mixture = 0;
        for (int b = 0; b < BANDS; b++) mixture += db10(at(i) * bands[b]) * weights[b] / sum;
        mixture = db(mixture);
        const double total = 0.5 * (d.full * at(i) + mixture);
        for (int b = 0; b < BANDS; b++) d.levels[i * BANDS + b] = at(i) * bands[b] + total - mixture;
        times[i] = at(i);
        fall[i] = -total;
    }
    const double stop = interp(56 + level, fall.data(), times.data(), TIMES);
    d.frames = std::min(std::max(CUT + (int)std::nearbyint(stop * RATE), FRAMES + HOP), MAX);
    return d;
}

struct Partial { double w; Cplx g; double c; }; // radians per sample, gain at the join, coherence

static std::vector<Partial> partials(const Vec& x) {
    constexpr int NFFT = 65536, CELL = HISTORY / 5;
    const Vec win = hanning(HISTORY), shortw = hanning(CELL);
    Vec y(HISTORY);
    double sum = 0, shorts = 0;
    for (int i = 0; i < HISTORY; i++) y[i] = win[i] * x[i], sum += win[i];
    for (double v : shortw) shorts += v;
    const Vec power = power_of(rfft(y, NFFT));
    const double mean = dot(x, x) / HISTORY;
    std::vector<int> k;
    for (int b : find_peaks(power, 0.0003 * sum * sum * mean, 10)) if (b > 110 && b < NFFT / 2 - 110) k.push_back(b);
    std::sort(k.begin(), k.end(), [&](int a, int b) { return power[a] < power[b]; });
    if (k.size() > 40) k.erase(k.begin(), k.end() - 40);
    std::vector<Partial> out;
    for (int b : k) {
        const double l = std::log(power[b - 1] + 1e-40), c = std::log(power[b] + 1e-40), r = std::log(power[b + 1] + 1e-40);
        const double w = (b + 0.5 * (l - r) / std::min(l - 2 * c + r, -1e-16)) * (2 * PI / NFFT);
        // Demodulate in five cells and drop peaks with inconsistent phase.
        Cplx z[5], turn = 0, g = 0;
        for (int i = 0; i < 5; i++) {
            const Cplx step = std::polar(1.0, -w);
            const int start = (i - 5) * CELL;
            Cplx p = std::polar(1.0, -w * start);
            for (int j = 0; j < CELL; j++, p *= step) z[i] += p * (x[HISTORY + start + j] * shortw[j] * 2 / shorts);
            if (i) turn += z[i] * std::conj(z[i - 1]);
        }
        const double speed = std::arg(turn) / CELL;
        double energy = 0;
        for (int i = 0; i < 5; i++) {
            energy += std::norm(z[i]) / 5;
            g += z[i] * std::polar(1.0, -speed * ((i - 5) * CELL + (CELL - 1) / 2.0)) / 5.0;
        }
        const double coherence = std::abs(g) / std::sqrt(energy + 1e-24);
        if (coherence > 0.92 && std::fabs(speed) < 2 * PI / RATE && std::norm(g) > 0.001 * mean) out.push_back({ w + speed, g, coherence });
    }
    std::stable_sort(out.begin(), out.end(), [](const Partial& a, const Partial& b) { return std::abs(a.g) < std::abs(b.g); });
    if (out.size() > 24) out.erase(out.begin(), out.end() - 24);
    return out;
}

// Take the partials out of x and continue them with slow random gain and phase, and with `drift` a
// wandering frequency as well.
static Vec modal(Vec& x, NumpyRng& rng, bool drift) {
    constexpr int KNOTS = 43, WIDTH = 110, BLOCKS = (LENGTH + WIDTH - 1) / WIDTH;
    const auto parts = partials(x);
    const size_t n = parts.size();
    Vec y(LENGTH, 0.0);
    if (!n) return y;
    const Vec am = rng.normals(n * KNOTS), pm = rng.normals(n * KNOTS), walk = drift ? rng.normals(n * KNOTS) : Vec();
    for (size_t p = 0; p < n; p++) {
        const double w = parts[p].w, depth = std::sqrt(std::max(0.0, 1 - sq(parts[p].c)));
        for (int i = 0; i < HISTORY; i++) x[i] -= (std::polar(1.0, w * (i - HISTORY)) * parts[p].g).real();
        Cplx u[KNOTS];
        double phase = 0, hz[KNOTS] = { 0 }, turned[KNOTS] = { 0 };
        for (int i = 0; i < KNOTS; i++) {
            if (i) phase += pm[p * KNOTS + i] * 0.65;
            u[i] = std::exp(Cplx(i ? am[p * KNOTS + i] * 0.42 : 0.0, phase) * depth);
        }
        const double step = 2 * PI * HOP / RATE;
        if (drift) {
            const double rho = std::exp(-0.1 / 0.45), bound = std::min(1.4, 0.002 * w * RATE / (2 * PI));
            double v = walk[p * KNOTS];
            for (int i = 1; i < KNOTS; i++) {
                v = rho * v + std::sqrt(1 - rho * rho) * walk[p * KNOTS + i];
                hz[i] = i < 2 ? 0.0 : clamp(v * 1.7 * depth, -bound, bound);
                turned[i] = turned[i - 1] + step * (hz[i - 1] + hz[i]) / 2;
            }
        }
        const auto curve = [&](int s) {
            const int i = s / HOP;
            const double f = (double)(s % HOP) / HOP;
            const Cplx c = u[i] + (u[i + 1] - u[i]) * f;
            return drift ? c * std::polar(1.0, turned[i] + step * f * (hz[i] + 0.5 * f * (hz[i + 1] - hz[i]))) : c;
        };
        Cplx cycles[WIDTH], a = curve(0);
        for (int i = 0; i < WIDTH; i++) cycles[i] = std::polar(1.0, w * i);
        for (int b = 0; b < BLOCKS; b++) {
            const Cplx next = curve((b + 1) * WIDTH), rot = std::polar(1.0, w * (b * WIDTH)) * parts[p].g;
            const Cplx c0 = rot * a, c1 = rot * (next - a) / (double)WIDTH;
            for (int i = 0; i < WIDTH && b * WIDTH + i < LENGTH; i++) {
                const Cplx c = c0 + c1 * (double)i;
                y[b * WIDTH + i] += c.real() * cycles[i].real() - c.imag() * cycles[i].imag();
            }
            a = next;
        }
    }
    return y;
}

static Vec noise(const Vec& x, NumpyRng& rng) { // the residual's spectrum, joined to its last 35 ms
    Vec w(HISTORY, 1.0), y(HISTORY);
    for (int i = 0; i < 1024; i++) w[i] = w[HISTORY - 1 - i] = sq(std::sin(0.5 * PI * i / 1023));
    for (int i = 0; i < HISTORY; i++) y[i] = w[i] * x[i];
    Vec prior = power_of(rfft(y, FFT));
    const double scale = dot(w, w);
    double mean = 0;
    for (auto& v : prior) mean += v /= scale;
    mean /= (double)prior.size();
    const Vec smooth = beside(prior, 59);
    for (size_t i = 0; i < prior.size(); i++) prior[i] = 0.98 * prior[i] + 0.02 * smooth[i] + std::max(1e-15, 1e-8 * mean);
    y = colored(prior, rng, FFT);
    Vec cov = irfft(flat(prior), FFT), error(MEMORY);
    cov.resize(HISTORY);
    for (int i = 0; i < MEMORY; i++) error[i] = x[HISTORY - MEMORY + i] - y[i];
    const Vec delta = fftconvolve(solve_toeplitz(Vec(cov.begin(), cov.begin() + MEMORY), error), cov);
    Vec out(y.begin() + MEMORY, y.begin() + MEMORY + LENGTH);
    for (size_t i = MEMORY; i < delta.size(); i++) out[i - MEMORY] += delta[i];
    return out;
}

static Vec shade(const Vec& y, const Vec& levels) { // levels: TIMES x BANDS dB
    constexpr int W = 4096, H = W / 2, B = H + 1;
    double centers[BANDS];
    for (int b = 0; b < BANDS; b++) centers[b] = (EDGES[b] + EDGES[b + 1]) / 2.0;
    Vec x(H + y.size() + W, 0.0), out(x.size(), 0.0), window(W), frame(W);
    std::copy(y.begin(), y.end(), x.begin() + H);
    for (int i = 0; i < W; i++) window[i] = std::sin(PI * (i + 0.5) / W);
    for (size_t j = 0; j < y.size() + H; j += H) {
        const double index = std::min((double)j / RATE / at(1), TIMES - 1.0);
        const int i = std::min((int)index, TIMES - 2);
        double row[BANDS];
        for (int b = 0; b < BANDS; b++) row[b] = levels[i * BANDS + b] + (index - i) * (levels[(i + 1) * BANDS + b] - levels[i * BANDS + b]);
        for (int m = 0; m < W; m++) frame[m] = x[j + m] * window[m];
        CVec z = rfft(frame);
        for (int b = 0; b < B; b++) z[b] *= db20(interp((double)b * RATE / W, centers, row, BANDS));
        const Vec v = irfft(z, W);
        for (int m = 0; m < W; m++) out[j + m] += v[m] * window[m];
    }
    return Vec(out.begin() + H, out.begin() + H + y.size());
}

static bool active(const Vec& x) { return dot(&x[CUT - 1102], &x[CUT - 1102], 1102) > 1e-7 * dot(x, x); }

// motion.damping and levels: loss curves for a sustained cymbal, or empty when it does not qualify.
static Vec sustained(const Vec& x) {
    const Vec past = table(x);
    const auto one = slope(past, 10), wide = slope(past, 16);
    const double end = db(dot(&x[CUT - 1102], &x[CUT - 1102], 1102) / 1102);
    double top = -1e300, drop = 1e300, low = 1e300, rise = 0, bass = 0, all = 0;
    for (int r = 0; r < PAST; r++) {
        const double v = past[r * COLS];
        top = std::max(top, v);
        if (r > PAST - 10) drop = std::min(drop, v - past[(r - 1) * COLS]);
        if (r >= 5) low = std::min(low, v), rise = std::max(rise, v - low);
        if (r >= PAST - 3) bass += past[r * COLS + 1] / 3, all += v / 3;
    }
    const double last = past[(PAST - 1) * COLS];
    if (last < top - 28 || end < last - 6 || !(-one[0] > 2 && -one[0] < 14) || drop < -5 || rise > 4 || bass > all - 2) return {};
    Vec levels(TIMES * BANDS);
    for (int b = 0; b < BANDS; b++) {
        const double khz = (EDGES[b] + EDGES[b + 1]) / 2000.0;
        const double local = clamp(-0.65 * one[b + 1] - 0.15 * one[0] - 0.2 * wide[b + 1], 2, 26);
        const double late = 0.20 * local + 0.80 * std::min(2.0 + 1.3 * khz + 0.9 * std::max(khz - 2, 0.0), 10.0);
        for (int i = 0; i < TIMES; i++) {
            const double early = -0.45 * std::expm1(-at(i) / 0.45);
            levels[i * BANDS + b] = -(at(i) - early) * late - early * local;
        }
    }
    return levels;
}

static Vec render(const Vec& mid, uint64_t seed, bool drift) {
    Vec x(mid.begin(), mid.begin() + CUT), out = mid;
    const double scale = peak(x);
    if (scale) for (auto& v : x) v /= scale;
    if (!active(x)) {
        fade_out(out, FRAMES, FRAMES - CUT);
        out.back() = 0;
        return out;
    }
    Decay d = decay(x);
    Vec slow = drift ? sustained(x) : Vec();
    drift = !slow.empty();
    if (drift) {
        d.levels = std::move(slow);
        d.frames = MAX;
    }
    Vec recent(HISTORY);
    for (int i = 0; i < HISTORY; i++) recent[i] = x[CUT - HISTORY + i] * std::pow(10.0, -d.full * (i - HISTORY) / RATE / 20);
    const double rms = std::sqrt(dot(recent, recent) / HISTORY);
    for (auto& v : recent) v /= rms;
    NumpyRng tones({ seed, 8864 }), fresh({ seed, 642 });
    const Vec partial = modal(recent, tones, drift);
    Vec tail = noise(recent, fresh);
    for (int i = 0; i < LENGTH; i++) tail[i] += partial[i];
    tail = shade(tail, d.levels);
    const int n = d.frames - CUT;
    fade_out(tail, n, std::min(n, (int)std::nearbyint(RATE * (d.frames == MAX ? 0.72 : 0.32))));
    out.resize(d.frames);
    for (int i = 0; i < n; i++) out[CUT + i] = tail[i] * (scale * rms);
    out.back() = 0;
    if (drift) { // drop a silent end, well before the taper
        Vec power(out.size() / HOP);
        double top = 0;
        for (size_t i = 0; i < power.size(); i++) {
            power[i] = dot(&out[i * HOP], &out[i * HOP], HOP) / HOP;
            if (i < 19) top = std::max(top, power[i]);
        }
        size_t last = power.size() - 1;
        while (last && !(power[last] > top * std::pow(10.0, -5.6))) last--;
        const size_t end = std::max<size_t>(FRAMES, (last + 1) * HOP) + 2 * HOP;
        if (end <= out.size() - (size_t)std::nearbyint(0.72 * RATE)) {
            out.resize(end);
            fade_out(out, end, 2 * HOP);
            out.back() = 0;
        }
    }
    if (!finite(out)) throw std::runtime_error("The cymbal tail is not finite");
    return out;
}
} // namespace cymbal

Vec extend(const Vec& mid, uint64_t seed, bool drift) { return cymbal::render(mid, seed, drift); }

// ---- kick.py: move the bass to a requested pitch -----------------------------------------------

static double ease(double x) { return 0.5 - 0.5 * std::cos(PI * clamp(x, 0, 1)); }

static double refine(const Vec& p, int i) { // parabolic peak in log power
    const double a = std::log(p[i - 1] + 1e-25), b = std::log(p[i] + 1e-25), c = std::log(p[i + 1] + 1e-25);
    return i + clamp(0.5 * (c - a) / std::max(2 * b - a - c, 1e-12), -0.5, 0.5);
}
static double dominant(const Vec& x, int per_hz) { // strongest 20 to 180 Hz peak
    const Vec p = power_of(rfft(x.data(), 8192, (size_t)per_hz * RATE));
    const auto at = std::max_element(p.begin() + 20 * per_hz, p.begin() + 180 * per_hz + 1);
    return refine(p, (int)(at - p.begin())) / per_hz;
}

static Vec clean(Vec x) { // take out the DC and infrasound the shift can leave
    constexpr int WINDOW = 441;
    if (!peak(x)) return x;
    const size_t n = x.size();
    Vec w(n);
    for (size_t i = 0; i < n; i++) w[i] = x[i] * x[i];
    w = box(w, WINDOW, Edge::Constant);
    const double floor = sq(0.025 * peak(x));
    for (auto& v : w) v = std::max(v, 0.0), v /= v + floor;
    for (int i = 0; i < 2; i++) w = box(w, WINDOW, Edge::Constant);
    const auto fade = [](double t) { return sq(std::sin(0.5 * PI * clamp(t, 0, 1))); };
    double area = 0, sum = 0;
    for (size_t i = 0; i < n; i++) {
        const double t = ((double)i - PREROLL) / RATE, end = ((double)n - 1 - PREROLL) / RATE;
        w[i] = w[i] < 1e-10 ? 0 : fade((t - 0.002) / 0.010) * fade((end - t) / 0.025) * std::min(w[i], 1.0);
        area += w[i];
    }
    if (area < WINDOW) return x;
    const Vec low = both_ways(tables::sos_low20, 3, x, 4410);
    for (size_t i = 0; i < n; i++) sum += x[i] -= w[i] * low[i];
    for (size_t i = 0; i < n; i++) x[i] -= w[i] * (sum / area);
    return x;
}

Vec tune(const Vec& x, double hz, Pitch& info) {
    const double source = dominant(x, 1), goal = std::max(0.75, 0.012 * hz);
    info = { source, hz, source, 0, 0 };
    Vec best = x;
    double actual = source;
    if (std::fabs(source - hz) > goal) {
        const int n = (int)x.size();
        CVec spec = rfft(x, 2 * (size_t)n);
        for (int i = 0; i <= n; i++) spec[i] *= 2 * (1 - ease((i * (RATE / (2.0 * n)) - 180) / 92));
        Vec gate(n);
        for (int i = 0; i < n; i++) gate[i] = std::fabs(x[i]);
        gate = maximum(gate, 662, Edge::Constant);
        const double top = peak(gate);
        for (int i = 0; i < n; i++) gate[i] = ease(gate[i] / (0.027 * top)) * ease((n - 1 - i) / 1280.0);
        std::map<double, CVec> cached;
        const auto search = [&] {
            for (int hold : { 22, 15, 8, 2 }) { // ms of untouched onset
                double delta = hz - source;
                for (int pass = 0; pass < 4; pass++) {
                    const double shift = clamp(delta, -std::min(0.72 * source, 90.0), std::min(1.7 * source, 78.0));
                    const double low = std::max(1.0, 3 - shift); // leave what would cross DC
                    CVec& z = cached[low];
                    if (z.empty()) {
                        z.assign(2 * (size_t)n, 0.0);
                        for (int i = 0; i <= n; i++) z[i] = spec[i] * ease((i * (RATE / (2.0 * n)) - low) / 14);
                        fft(z, false);
                    }
                    Vec y(n);
                    for (int i = 0; i < n; i++) {
                        const double u = std::max(((double)i - PREROLL) / RATE - hold * 0.001, 0.0);
                        const double phase = u < 0.012 ? u * u / 0.024 : u - 0.006;
                        y[i] = x[i] + gate[i] * (z[i] * (std::polar(1.0, 2 * PI * shift * phase) - 1.0)).real();
                    }
                    const double got = dominant(y, 1);
                    if (std::fabs(got - hz) < std::fabs(actual - hz)) {
                        best = std::move(y);
                        actual = got;
                        info.shift = shift;
                        info.hold_ms = hold;
                        if (std::fabs(actual - hz) <= goal) return;
                    }
                    if (std::fabs(delta - shift) > 1e-4) break;
                    delta += hz - got;
                }
            }
        };
        search();
    }
    best = clean(std::move(best));
    info.output = clamp(dominant(best, 4), 20, 180);
    return best;
}

// ---- render.py ---------------------------------------------------------------------------------

Audio finish(Nets& nets, const Vec& prefix, Instrument k, uint64_t seed, double width, double hz, TailMode mode, Pitch& pitch) {
    Vec mid = complete(nets, prefix, k, seed);
    if (mode == TailMode::Fixed) {
        fade_out(mid, mid.size(), 5292);
        mid.back() = 0;
    } else {
        mid = extend(mid, seed, mode == TailMode::Motion);
    }
    pitch = {};
    if (hz > 0) mid = tune(mid, hz, pitch);
    Audio out = width > 0 ? widen(nets, mid, k, width, seed) : Audio{ mid };
    const double top = peak(out);
    if (!(top > 1e-12 && top < 1e12)) throw std::runtime_error("The finished hit is silent or not finite");
    for (auto& c : out) for (auto& v : c) v *= 0.8 / top;
    return out;
}

} // namespace drumform
