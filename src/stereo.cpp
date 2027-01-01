// stereo.cpp: a side signal from a small flow over energies, lags and phases (finish/stereo.py).
#include "finish.h"
#include "grid.h"
#include "rng.h"
#include "tables_generated.h"

namespace drumform {
namespace {

constexpr int ROWS = 13, BANDS = 8, SIZE = ROWS * BANDS, COUNT = ROWS + 2 * BANDS, VALUES = COUNT + 4 * BANDS + 4;
const double TIME[ROWS - 1] = { 512, 1024, 2048, 4096, 8192, 12288, 20480, 32768, 40960, 53248, 66560, 77824 };
const int SPLIT[3] = { 0, 5, ROWS };
double knot(int r) { return r < 5 ? 50 : r < 8 ? 100 : 300; }
double edge(int b) { return RATE / 256.0 * (1 << b); }

struct Cells { // the whole hit on one grid, in time and octave cells
    Grid grid;
    std::vector<int> cell;
    Vec floor;
    Cells() : grid(widths()), cell(grid.n), floor(grid.n) {
        Vec count(SIZE, 0.0);
        for (size_t i = 0; i < grid.n; i++) {
            int r = 0, b = 0;
            while (r < ROWS - 1 && TIME[r] < grid.center[i]) r++;
            while (b < BANDS - 1 && edge(b) < grid.freq[i]) b++;
            count[cell[i] = r * BANDS + b]++;
        }
        for (size_t i = 0; i < grid.n; i++) floor[i] = 0.05 / count[cell[i]];
    }
    static std::vector<int> widths() {
        std::vector<int> w(8, 128);
        w.insert(w.end(), 12, 256);
        w.insert(w.end(), 16, 512);
        w.insert(w.end(), 73, 1024);
        w.push_back(1160);
        return w;
    }
    Vec dot(const Vec& x, const Vec& y) const {
        Vec s(SIZE, 0.0);
        for (size_t i = 0; i < x.size(); i++) s[cell[i]] += x[i] * y[i];
        return s;
    }
    void remove(Vec& x, const Vec& v) const {
        const Vec d = dot(v, x);
        for (size_t i = 0; i < x.size(); i++) x[i] -= v[i] * d[cell[i]];
    }
    Vec normalize(Vec x) const {
        Vec s = dot(x, x);
        for (auto& v : s) v = std::sqrt(v), v = v > 1e-12 ? 1 / v : 0;
        for (size_t i = 0; i < x.size(); i++) x[i] *= s[cell[i]];
        return x;
    }
};
const Cells& cells() { static const Cells c; return c; }

void unit(Vec& x) {
    const double e = norm(x);
    if (!(e >= 1e-12) || !std::isfinite(e)) throw std::runtime_error("Silent or invalid stereo input");
    for (auto& v : x) v /= e;
}
Vec united(Vec x) { unit(x); return x; }
void axpy(Vec& x, double a, const Vec& y) { for (size_t i = 0; i < x.size(); i++) x[i] += a * y[i]; }

struct Basis { Vec level, u, v; };

Basis frame(Vec m) {
    unit(m);
    Basis b;
    const Vec a = cells().grid.forward(m);
    b.level = cells().dot(a, a);
    for (auto& v : b.level) v = std::sqrt(v);
    b.u = cells().normalize(a);
    b.v = cells().grid.forward(analytic_imag(m, 2 * m.size()));
    cells().remove(b.v, b.u);
    b.v = cells().normalize(std::move(b.v));
    return b;
}

void marginals(const Vec& x, double* rows, double* bands) {
    std::fill_n(rows, ROWS, 0.0);
    std::fill_n(bands, BANDS, 0.0);
    for (int i = 0; i < SIZE; i++) rows[i / BANDS] += x[i] * x[i], bands[i % BANDS] += x[i] * x[i];
    for (int r = 0; r < ROWS; r++) rows[r] = std::sqrt(rows[r]);
    for (int b = 0; b < BANDS; b++) bands[b] = std::sqrt(bands[b]);
}

Vec context(const Vec& x, const double* m, Instrument k, double q) { // m: the first two seconds
    double rows[ROWS], bands[BANDS], top = 0;
    Vec c(INSTRUMENTS, 0.0), p(FRAMES);
    c[k] = 1;
    c.push_back(std::log(q / (1 - q)));
    double sum = 0;
    for (int i = 0; i < FRAMES; i++) {
        p[i] = sum += m[i] * m[i];
        top = std::max(top, std::fabs(m[i]));
    }
    for (auto& v : p) v /= sum;
    c.push_back(std::log1p(p[PREROLL + 220 - 1]));
    for (double f : { 0.10, 0.50, 0.95, 0.99 })
        c.push_back(std::log1p(std::max(((double)(std::lower_bound(p.begin(), p.end(), f) - p.begin()) - PREROLL) * 1000 / RATE, 0.0)));
    c.push_back(std::log1p(20 * std::log10(top / std::sqrt(sum / FRAMES))));
    marginals(x, rows, bands);
    for (double v : x) c.push_back(std::asinh(64 * v));
    for (int r = 0; r < ROWS; r++) c.push_back(std::asinh(knot(r) * rows[r]));
    for (double v : bands) c.push_back(std::asinh(50 * v));
    return c;
}

Vec velocity(const Nets& nets, const Vec& z, const Vec& c, double t) {
    const double a = PI * t;
    Vec h = z;
    h.insert(h.end(), c.begin(), c.end());
    for (double v : { 4 * t - 2, std::sin(a), std::cos(a), std::sin(2 * a), std::cos(2 * a) }) h.push_back(v);
    for (int i = 0; i < 8; i += 2) {
        const HostArray& w = nets.array("stereo.p" + std::to_string(i));
        const HostArray& b = nets.array("stereo.p" + std::to_string(i + 1));
        Vec y(b.size());
        for (size_t r = 0; r < y.size(); r++) {
            y[r] = dot(&w.d[r * h.size()], h.data(), h.size()) + b[r];
            if (i < 6) y[r] /= 1 + std::exp(-y[r]);
        }
        h = std::move(y);
    }
    const double s = (2 * t - 1) / (t * t + (1 - t) * (1 - t));
    for (size_t i = 0; i < h.size(); i++) h[i] += s * z[i];
    return h;
}

// Three arrays of cell amplitudes: along the mid, along its quadrature, and independent.
Vec unpack(const Vec& x, const Vec& values) {
    double base[ROWS], bands[BANDS], sum = 0;
    marginals(x, base, bands);
    Vec lengths(ROWS), out(3 * SIZE, 0.0);
    for (int r = 0; r < ROWS; r++) {
        const double k = knot(r);
        lengths[r] = std::min(std::sinh(clamp(values[r] + std::asinh(k * base[r]), 0, std::asinh(k))) / k, base[r] * 16);
        sum += lengths[r];
    }
    if (sum > 1e-8) unit(lengths);
    else std::copy_n(base, ROWS, lengths.begin());
    for (int j = 0; j < 2; j++) {
        const int lo = SPLIT[j], hi = SPLIT[j + 1];
        const double total = std::sqrt(dot(&lengths[lo], &lengths[lo], hi - lo));
        if (total < 1e-10) continue;
        double w[ROWS][BANDS], share[BANDS], local[BANDS], s = 0;
        for (int b = 0; b < BANDS; b++) {
            local[b] = 0;
            for (int r = lo; r < hi; r++) local[b] += sq(x[r * BANDS + b]), w[r][b] = sq(x[r * BANDS + b]) + 1e-7;
            local[b] = std::sqrt(local[b]);
            s += share[b] = std::sinh(clamp(values[ROWS + j * BANDS + b] + std::asinh(50 * local[b]), 0, std::asinh(50.0))) / 50;
        }
        Vec freq = s < 1e-8 ? Vec(local, local + BANDS) : Vec(share, share + BANDS);
        unit(freq);
        for (int pass = 0; pass < 12; pass++) { // fit both marginals, time last
            for (int b = 0; b < BANDS; b++) {
                double t = 0;
                for (int r = lo; r < hi; r++) t += w[r][b];
                for (int r = lo; r < hi; r++) w[r][b] *= sq(freq[b] * total) / std::max(t, 1e-20);
            }
            for (int r = lo; r < hi; r++) {
                double t = 0;
                for (int b = 0; b < BANDS; b++) t += w[r][b];
                for (int b = 0; b < BANDS; b++) w[r][b] *= sq(lengths[r]) / std::max(t, 1e-20);
            }
        }
        for (int b = 0; b < BANDS; b++) {
            double power = 0, cross = 0, p[3];
            for (int r = lo; r < hi; r++) power += w[r][b], cross += x[r * BANDS + b] * std::sqrt(w[r][b]);
            for (int i = 0; i < 2; i++) {
                p[i] = std::sinh(clamp(values[COUNT + (2 * j + i) * BANDS + b], -std::asinh(6.0), std::asinh(6.0))) / 6;
                p[i] *= local[b] * std::sqrt(power) / std::max(cross, 1e-12);
            }
            const double length = std::max(std::hypot(p[0], p[1]), 1.0);
            p[0] /= length;
            p[1] /= length;
            p[2] = std::sqrt(std::max(1 - p[0] * p[0] - p[1] * p[1], 0.0));
            for (int i = 0; i < 3; i++)
                for (int r = lo; r < hi; r++) out[i * SIZE + r * BANDS + b] = p[i] * std::sqrt(w[r][b]);
        }
    }
    return out;
}

Vec sample(const Nets& nets, const Vec& cond, const Vec& x, NumpyRng& rng, double* cues) {
    const HostArray &mu = nets.array("stereo.mu"), &sd = nets.array("stereo.sd"), &scale = nets.array("stereo.scale"), &bias = nets.array("stereo.bias");
    Vec c(cond.size());
    for (size_t i = 0; i < c.size(); i++) c[i] = clamp((cond[i] - mu[i]) / sd[i], -4, 4);
    Vec z = rng.normals(VALUES);
    constexpr int steps = 12;
    for (int i = 0; i < steps; i++) { // midpoint rule
        Vec mid = z;
        axpy(mid, 0.5 / steps, velocity(nets, z, c, (double)i / steps));
        axpy(z, 1.0 / steps, velocity(nets, mid, c, (i + 0.5) / steps));
    }
    for (int i = 0; i < VALUES; i++) z[i] *= scale[i];
    for (int i = 0; i < COUNT; i++) {
        z[i] += bias[i];
        for (size_t j = 0; j < c.size(); j++) z[i] += c[j] * bias[(j + 1) * COUNT + i];
    }
    const int swap = rng.sign();
    for (int i = COUNT; i < VALUES; i++) if (i < VALUES - 4 || i >= VALUES - 2) z[i] *= swap;
    std::copy_n(&z[VALUES - 4], 4, cues);
    return unpack(x, z);
}

Vec render_side(const Basis& b, const Vec& code, NumpyRng& rng) {
    Vec raw = rng.normals(FRAMES);
    for (int i = 0; i < FRAMES; i++) raw[i] *= std::sqrt(sq(b.u[i]) + sq(b.v[i]) + cells().floor[i]);
    cells().remove(raw, b.u);
    cells().remove(raw, b.v);
    raw = cells().normalize(std::move(raw));
    for (int i = 0; i < FRAMES; i++) {
        const int c = cells().cell[i];
        raw[i] = code[c] * b.u[i] + code[SIZE + c] * b.v[i] + code[2 * SIZE + c] * raw[i];
    }
    return cells().grid.inverse(std::move(raw));
}

Vec align(const Vec& m, const Vec& side, const Vec& fade, const double* cues) { // a direct cue and one reflection
    const size_t n = m.size();
    const double peak = 1 / (1 + std::exp(-clamp(cues[0], -7, 4))), most = std::asinh(441 / 4.0);
    const int shift = (int)std::nearbyint(4 * std::sinh(clamp(cues[1], -most, most)));
    const double rho = clamp(std::sinh(clamp(cues[2], -3, 3)) / 9, -peak, peak);
    Vec u(n);
    for (size_t i = 0; i < n; i++) u[i] = m[i] * fade[i];
    unit(u);
    const Vec y = united(side);
    Vec rest = y, result(n, 0.0);
    axpy(rest, -dot(y, u), u);
    axpy(result, rho, u);
    double left = 1 - rho * rho;
    if (peak > 0.30 && shift && peak > std::fabs(rho) + 0.02) {
        Vec v(n, 0.0);
        for (size_t i = 0; i < n; i++) {
            const ptrdiff_t at = (ptrdiff_t)i - shift;
            if (at >= 0 && at < (ptrdiff_t)n) v[i] = m[at] * fade[i];
        }
        const double length = norm(v);
        if (length > 0.05 * norm(m)) {
            for (auto& s : v) s /= length;
            const double a = dot(v, u);
            axpy(v, -a, u);
            const double b = norm(v);
            if (b > 0.15) {
                for (auto& s : v) s /= b;
                const double value = (std::copysign(peak, cues[3]) - a * rho) / b;
                if (std::fabs(value) < std::sqrt(left)) {
                    axpy(result, value, v);
                    left -= value * value;
                    axpy(rest, -dot(rest, v), v);
                }
            }
        }
    }
    if (norm(rest) < 1e-10) return y;
    axpy(result, std::sqrt(left), united(rest));
    return result;
}

// Where the side may sound: short look-ahead, smooth release. With `bridge` the gate opens 50 dB
// further down through the join of an extended hit.
Vec gate(const Vec& m, bool bridge) {
    const size_t n = m.size();
    Vec p(n);
    double total = 0;
    for (size_t i = 0; i < n; i++) total += p[i] = m[i] * m[i];
    if (bridge) { // integrate from the quiet end for precision
        std::reverse(p.begin(), p.end());
        p = box(p, 883, Edge::Constant, -384);
        std::reverse(p.begin(), p.end());
    } else {
        p = box(p, 883, Edge::Constant, 384);
    }
    for (size_t i = 0; i < n; i++) {
        const double floor = bridge ? std::pow(10.0, -5 - 5 * clamp(((double)i - 66560) / (77824 - 66560), 0, 1)) : 1e-5;
        p[i] = std::max(p[i] * 883, 0.0);
        p[i] /= p[i] + floor * total;
    }
    p = box(p, 201, Edge::Constant);
    for (size_t i = 0; i < n; i++) if (p[i] < 1e-8 || i < PREROLL) p[i] = 0;
    for (int i = 0; i < 24; i++) p[PREROLL + i] *= sq(std::sin(0.5 * PI * i / 23));
    for (int i = 0; i < 1024; i++) p[n - 1024 + i] *= i == 1023 ? 0 : sq(std::cos(0.5 * PI * i / 1023));
    return p;
}

Vec low_cut(Vec x, const Vec& fade) {
    double area = 0, sum = 0;
    for (double v : fade) area += v;
    if (area <= 1e-12) throw std::runtime_error("No room for a side signal after the onset");
    for (int pass = 0; pass < 2; pass++) {
        const Vec low = both_ways(tables::sos_low20, 3, x, 4410);
        for (size_t i = 0; i < x.size(); i++) x[i] -= fade[i] * low[i];
    }
    for (double v : x) sum += v;
    axpy(x, -sum / area, fade);
    return x;
}

Vec balance(Vec m, Vec side, const Vec& fade, double q) { // keep left and right within 3 dB
    unit(m);
    Vec s = united(low_cut(std::move(side), fade));
    const double rho = dot(m, s), limit = std::tanh(3 * std::log(10.0) / 20) / (2 * std::sqrt(q * (1 - q)));
    if (std::fabs(rho) <= limit) return s;
    const auto axis = [&](Vec v) {
        for (size_t i = 0; i < v.size(); i++) v[i] *= fade[i];
        v = low_cut(std::move(v), fade);
        axpy(v, -dot(s, v), s);
        return v;
    };
    Vec z = axis(m);
    if (norm(z) < 1e-10) z = axis(analytic_imag(m, 2 * m.size()));
    unit(z);
    const double b = dot(m, z), theta = std::acos(limit / std::hypot(rho, b)) - std::atan2(std::fabs(b), std::fabs(rho));
    const double c = std::cos(theta), d = std::copysign(1.0, rho * b) * std::sin(theta);
    for (size_t i = 0; i < s.size(); i++) s[i] = s[i] * c - d * z[i];
    return s;
}

double bass_power(const Vec& x) { // below 120 Hz
    const CVec z = rfft(x);
    const size_t n = (120 * x.size() + RATE - 1) / RATE;
    double p = -std::norm(z[0]);
    for (size_t i = 0; i < n; i++) p += 2 * std::norm(z[i]);
    return p / (double)x.size();
}

Vec guard(const Vec& m, Vec side, const Vec& fade, double q) { // less inversion in the low end
    const double target = std::max(0.0025, 0.75 * (1 - q) * bass_power(m) / dot(m, m)) / q;
    double power = bass_power(side);
    for (int pass = 0; pass < 3 && power > target * 1.05; pass++) {
        const double gain = std::sqrt(target * std::max(0.0, 1 - power) / (power * (1 - target)));
        const Vec low = both_ways(tables::sos_bass155, 3, side, 4410);
        Vec next = side;
        for (size_t i = 0; i < next.size(); i++) next[i] -= (1 - gain) * fade[i] * low[i];
        next = balance(m, std::move(next), fade, q);
        const double after = bass_power(next);
        if (after >= power) break;
        side = std::move(next);
        power = after;
    }
    return side;
}

constexpr int BRIDGE = 66560, BRIDGE_END = 77824, W = 4096, H = W / 4, B = W / 2 + 1;

// Follow a mid longer than two seconds with smooth random phase offsets, from BRIDGE on.
Vec follow(const Vec& m, const Basis& basis, const Vec& code, NumpyRng& rng) {
    double pm[BANDS] = { 0 }, ps[BANDS] = { 0 }, mids = 1e-5, sides = 1e-5, gain[BANDS], center[BANDS], re[BANDS], im[BANDS];
    Cplx mean[BANDS] = {};
    for (int b = 0; b < BANDS; b++) {
        for (int r = 8; r < ROWS; r++) {
            const int i = r * BANDS + b;
            const double w = r - 7, x = basis.level[i], a = code[i], c = code[SIZE + i], e = code[2 * SIZE + i], s = a * a + c * c + e * e;
            pm[b] += w * x * x;
            ps[b] += w * s;
            mean[b] += w * std::sqrt(s) * Cplx(a, -c);
        }
        mids += pm[b];
        sides += ps[b];
    }
    const double ratio = std::sqrt(sides / mids), floor = 0.02 * mids;
    for (int b = 0; b < BANDS; b++) {
        gain[b] = std::sqrt((ps[b] + floor * ratio * ratio) / (pm[b] + floor));
        gain[b] = std::log(clamp(gain[b] / std::max(ratio, 1e-12), 0.33, 3) * clamp(ratio, 0.33, 3));
        mean[b] /= std::max(ps[b], 1e-16);
        re[b] = mean[b].real();
        im[b] = mean[b].imag();
        center[b] = edge(0) / std::sqrt(2.0) * (1 << b);
    }
    const double persistence = std::exp(-H / (RATE * 0.6));
    Vec strength(B), phase(B), spread(B), depth(B);
    for (int i = 0; i < B; i++) {
        const double hz = (double)i * RATE / W;
        const Cplx d(interp(hz, center, re, BANDS), interp(hz, center, im, BANDS));
        phase[i] = std::arg(d);
        spread[i] = std::sqrt(-2 * std::log(clamp(std::abs(d), 0.01, 1)));
        double attenuation = 3 / 8.0;
        const double lags[3] = { 3 / 8.0, 1 / 8.0, 1 / 8.0 };
        for (int l = 0; l < 3; l++) attenuation += lags[l] * std::exp(-sq(spread[i]) * (1 - std::pow(persistence, l + 1)));
        strength[i] = std::exp(interp(hz, center, gain, BANDS)) / std::sqrt(attenuation);
        depth[i] = 0.09 * std::sqrt(std::max(1 - std::norm(d), 0.0));
    }
    const size_t begin = BRIDGE - (W - H);
    Vec x(m.begin() + begin, m.end()), window(W);
    const double level = std::sqrt(dot(m.data(), m.data(), FRAMES));
    for (auto& v : x) v /= level;
    x.resize(x.size() + W, 0.0);
    for (int i = 0; i < W; i++) window[i] = std::sin(PI * (i + 0.5) / W) / std::sqrt(2.0);
    const size_t rows = (x.size() - W) / H + 1;
    Vec noise = rng.normals(rows * B), motion = gaussian(rng.normals(rows + 24), 3.0), out(x.size(), 0.0), last(B, 0.0);
    along_rows(noise, B, [](const Vec& r) { return gaussian(r, 5.0, Edge::Wrap); });
    const double scale = std::sqrt(2 * std::sqrt(PI) * 5.0), fresh = std::sqrt(1 - persistence * persistence);
    for (size_t r = 0; r < rows; r++) {
        Vec w(W);
        for (int i = 0; i < W; i++) w[i] = x[r * H + i] * window[i];
        CVec z = rfft(w);
        const double drift = motion[r + 12] * std::sqrt(6 * std::sqrt(PI));
        for (int i = 0; i < B; i++) {
            last[i] = r ? noise[r * B + i] * scale * fresh + persistence * last[i] : noise[i] * scale;
            z[i] *= std::polar(strength[i] * std::exp(drift * depth[i] - sq(depth[i])), phase[i] + spread[i] * last[i]);
        }
        w = irfft(z, W);
        for (int i = 0; i < W; i++) out[r * H + i] += w[i] * window[i];
    }
    return Vec(out.begin() + W - H, out.begin() + W - H + (m.size() - BRIDGE));
}

Vec join(Vec side, const Vec& tail) { // cosine blend corrected for correlation
    const int n = BRIDGE_END - BRIDGE;
    const double* u = &side[BRIDGE];
    const double rho = dot(u, tail.data(), n) / std::max(std::sqrt(dot(u, u, n) * dot(tail.data(), tail.data(), n)), 1e-20);
    for (int i = 0; i < n; i++) {
        const double w = sq(std::sin(0.5 * PI * i / (n - 1)));
        side[BRIDGE + i] = ((1 - w) * side[BRIDGE + i] + w * tail[i]) / std::sqrt(1 - 2 * (1 - clamp(rho, -0.5, 1)) * w * (1 - w));
    }
    side.resize(BRIDGE_END);
    side.insert(side.end(), tail.begin() + n, tail.end());
    return side;
}

} // namespace

Audio widen(const Nets& nets, const Vec& m, Instrument k, double q, uint64_t seed) {
    const bool longer = m.size() > FRAMES;
    const Basis basis = frame(Vec(m.begin(), m.begin() + FRAMES));
    NumpyRng rng({ seed });
    double cues[4];
    const Vec code = sample(nets, context(basis.level, m.data(), k, q), basis.level, rng, cues);
    Vec side = render_side(basis, code, rng);
    if (longer) side = join(std::move(side), follow(m, basis, code, rng));
    const Vec fade = gate(m, longer);
    for (size_t i = 0; i < side.size(); i++) side[i] *= fade[i];
    side = align(m, side, fade, cues);
    side = balance(m, std::move(side), fade, q);
    side = guard(m, std::move(side), fade, q);
    unit(side);
    const double gain = norm(m) * std::sqrt(q / (1 - q));
    Audio out(2, m);
    axpy(out[0], gain, side);
    axpy(out[1], -gain, side);
    return out;
}

} // namespace drumform
