#include "grid.h"

#include <memory>
#include <mutex>

namespace drumform {

const char* const CLASSES[INSTRUMENTS] = { "kick", "snare", "clap", "hat", "cymbal", "perc" };

Grid::Grid(std::vector<int> w) : widths(std::move(w)) {
    std::vector<size_t> edges;
    for (int k : widths) {
        edges.push_back(n);
        for (int i = 0; i < k; i++) {
            freq.push_back((i + 0.5) * (RATE * 0.5 / k));
            center.push_back((double)n + 0.5 * k - 0.5);
        }
        if (!runs_.empty() && runs_.back().width == k) runs_.back().count++;
        else runs_.push_back({ n, k, 1 });
        n += k;
    }
    for (size_t b = 1; b < widths.size(); b++) {
        const int half = std::min(widths[b - 1], widths[b]) / 2;
        for (int i = 0; i < half; i++) {
            left_.push_back((int)edges[b] - half + i);
            right_.push_back((int)edges[b] + half - 1 - i);
            const double a = PI * 0.5 * ((i + 0.5) / (2.0 * half));
            cos_.push_back(std::cos(a));
            sin_.push_back(std::sin(a));
        }
    }
}

const Grid& Grid::uniform() {
    static const Grid g(std::vector<int>(T, HOP));
    return g;
}

void Grid::fold(Vec& x, double sign) const {
    for (size_t i = 0; i < left_.size(); i++) {
        double& l = x[left_[i]];
        double& r = x[right_[i]];
        const double a = l, b = r, s = sign * sin_[i];
        l = cos_[i] * a - s * b;
        r = cos_[i] * b + s * a;
    }
}

void Grid::transform(Vec& x) const {
    if (x.size() != n) throw std::invalid_argument("Expected a complete signal");
    for (const Run& r : runs_) dct4(&x[r.start], r.width, r.count);
}

// ---- bass of the uniform grid: only 8 of 128 coefficients, so apply the cosines directly -------

namespace {
struct LowBasis {
    double w[LOW][HOP], c[HOP / 2], s[HOP / 2];
    LowBasis() {
        for (int k = 0; k < LOW; k++)
            for (int i = 0; i < HOP; i++) w[k][i] = std::cos(PI / HOP * (k + 0.5) * (i + 0.5)) * std::sqrt(2.0 / HOP);
        for (int i = 0; i < HOP / 2; i++) {
            const double a = PI * 0.5 * ((i + 0.5) / HOP);
            c[i] = std::cos(a);
            s[i] = std::sin(a);
        }
    }
};
const LowBasis& low_basis() { static const LowBasis b; return b; }

void fold_uniform(Vec& x, double sign) {
    const LowBasis& b = low_basis();
    for (int t = 1; t < T; t++) {
        double* edge = &x[(size_t)t * HOP];
        for (int i = 0; i < HOP / 2; i++) {
            double& l = edge[i - HOP / 2];
            double& r = edge[HOP / 2 - 1 - i];
            const double p = l, q = r, s = sign * b.s[i];
            l = b.c[i] * p - s * q;
            r = b.c[i] * q + s * p;
        }
    }
}
} // namespace

Vec low_uniform(const Vec& wave) {
    const LowBasis& b = low_basis();
    Vec x = wave, y((size_t)T * LOW);
    fold_uniform(x, 1);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < LOW; k++) y[(size_t)t * LOW + k] = dot(&x[(size_t)t * HOP], b.w[k], HOP);
    return y;
}

Vec up_uniform(const Vec& low) {
    const LowBasis& b = low_basis();
    Vec x(N, 0.0);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < LOW; k++) {
            const double v = low[(size_t)t * LOW + k];
            for (int i = 0; i < HOP; i++) x[(size_t)t * HOP + i] += v * b.w[k][i];
        }
    fold_uniform(x, -1);
    return x;
}

Vec bass_part(const Vec& wave) { return up_uniform(low_uniform(wave)); }
Vec treble_part(const Vec& wave) {
    Vec x = bass_part(wave);
    for (size_t i = 0; i < x.size(); i++) x[i] = wave[i] - x[i];
    return x;
}

// ---- instrument partitions ---------------------------------------------------------------------

static std::vector<int> family(Instrument k) {
    std::vector<int> w;
    auto add = [&w](int width, int count) { w.insert(w.end(), count, width); };
    switch (k) {
        case KICK: add(32, 8); add(128, 70); add(2048, 3); add(4096, 3); add(5120, 1); break;
        case SNARE: add(32, 8); add(128, 9); add(256, 1); add(128, 7); add(256, 12); add(512, 53); break;
        case CLAP: add(32, 8); add(128, 46); add(256, 6); add(512, 49); break;
        case HAT: add(32, 8); add(64, 2); add(256, 2); add(128, 1); add(512, 2); add(1024, 2); add(2048, 1); add(4096, 5); add(6144, 1); break;
        case CYMBAL: add(32, 12); add(128, 1); add(512, 1); add(8192, 1); add(16384, 1); add(7168, 1); break;
        default: add(32, 8); add(128, 3); add(256, 2); add(128, 1); add(256, 1); add(1024, 1); add(256, 2); add(512, 1); add(2048, 1); add(512, 53); break;
    }
    return w;
}

static const int CUTS[] = { 0, 1, 2, 4, 8, 12, 16, 24, 32, 46, 64, 84, 96, 112, 128 };

Member::Member(Instrument k) : grid(family(k)) {
    if (grid.n != N) throw std::logic_error("A partition does not cover the prefix");
    // Interleave short blocks in frequency order, and stripe long ones across the tokens they span.
    int start = 0;
    for (size_t b = 0; b < grid.widths.size();) {
        const int width = grid.widths[b];
        size_t e = b;
        while (e < grid.widths.size() && grid.widths[e] == width) e++;
        const int count = (int)(e - b);
        if (width < HOP) {
            const int per = HOP / width;
            for (int g = 0; g < count / per; g++)
                for (int f = 0; f < width; f++)
                    for (int j = 0; j < per; j++) order_.push_back(start + g * HOP + j * width + f);
        } else {
            const int span = width / HOP;
            for (int g = 0; g < count; g++)
                for (int s = 0; s < span; s++)
                    for (int f = 0; f < HOP; f++) order_.push_back(start + g * width + f * span + s);
        }
        start += count * width;
        b = e;
    }
    // In long blocks each token takes neighboring bins within a treble band.
    std::vector<int> base = order_;
    start = 0;
    for (int width : grid.widths) {
        if (width > HOP) {
            const int row = start / HOP, rows = width / HOP;
            for (size_t c = 0; c + 1 < std::size(CUTS); c++) {
                const int a = CUTS[c], n = CUTS[c + 1] - a;
                if (a < LOW) continue;
                for (int i = 0; i < rows * n; i++) { // i runs over the transposed block
                    const int from = (row + i % rows) * HOP + a + i / rows;
                    order_[(size_t)(row + i / n) * HOP + a + i % n] = base[from];
                }
            }
        }
        start += width;
    }
}

const Member& Member::get(Instrument k) {
    static std::mutex lock;
    static std::unique_ptr<Member> cache[INSTRUMENTS];
    std::lock_guard<std::mutex> hold(lock);
    if (!cache[k]) cache[k] = std::make_unique<Member>(k);
    return *cache[k];
}

bool Member::long_blocks() const {
    for (int w : grid.widths) if (w >= 4096) return true;
    return false;
}

Vec Member::low_b(const Vec& wave) const {
    const Vec x = grid.forward(wave);
    Vec y((size_t)T * LOW);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < LOW; k++) y[(size_t)t * LOW + k] = x[order_[(size_t)t * HOP + k]];
    return y;
}

Vec Member::up_b(const Vec& low) const {
    Vec x(N, 0.0);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < LOW; k++) x[order_[(size_t)t * HOP + k]] = low[(size_t)t * LOW + k];
    return grid.inverse(std::move(x));
}

namespace {
constexpr int TERMS = 18;
constexpr double SPAN_LO = 0.485, SPAN_HI = 1.0 + 1e-12;
struct Series {
    double f[TERMS], h[TERMS]; // 1/(1+c) and 1/(c(1+c)) in s = c^2
    Series() {
        const int m = 64;
        for (int j = 0; j < TERMS; j++) {
            f[j] = h[j] = 0;
            for (int i = 0; i < m; i++) {
                const double a = PI * (i + 0.5) / m;
                const double c = std::sqrt(0.5 * (SPAN_HI + SPAN_LO) + 0.5 * (SPAN_HI - SPAN_LO) * std::cos(a));
                const double w = (j ? 2.0 : 1.0) / m * std::cos(j * a);
                f[j] += w / (1 + c);
                h[j] += w / (c * (1 + c));
            }
        }
    }
};
const Series& coefficients() { static const Series s; return s; }
} // namespace

Vec Member::series(const double* a, const Vec& u, const double* b, const Vec& v) const {
    const size_t n = u.size();
    Vec p(n, 0.0), q(n, 0.0); // b[j+1], b[j+2]
    const double k = 2.0 / (SPAN_HI - SPAN_LO), m = -(SPAN_HI + SPAN_LO) / (SPAN_HI - SPAN_LO);
    for (int j = TERMS - 1; j >= 0; j--) {
        Vec s(n, 0.0);
        if (j < TERMS - 1) s = low_uniform(up_b(low_b(up_uniform(p))));
        const double two = j ? 2.0 : 1.0;
        for (size_t i = 0; i < n; i++) {
            double x = two * (k * s[i] + m * p[i]) - q[i];
            x += a[j] * u[i];
            if (b) x += b[j] * v[i];
            q[i] = p[i];
            p[i] = x;
        }
    }
    return p;
}

Vec Member::forward(const Vec& wave) const {
    const Series& c = coefficients();
    const Vec u = low_uniform(wave);
    const Vec w = low_uniform(up_b(low_b(wave)));
    const Vec z = up_uniform(series(c.f, u, c.h, w));
    Vec x(N);
    for (int i = 0; i < N; i++) x[i] = wave[i] - z[i];
    x = grid.forward(std::move(x));
    Vec out(N);
    for (int i = 0; i < N; i++) out[i] = x[order_[i]];
    for (int t = 0; t < T; t++)
        for (int k = 0; k < LOW; k++) out[(size_t)t * HOP + k] = u[(size_t)t * LOW + k];
    return out;
}

Vec Member::inverse(const Vec& tokens) const {
    const Series& c = coefficients();
    Vec x(N), u((size_t)T * LOW);
    for (int i = 0; i < N; i++) {
        const bool low = i % HOP < LOW;
        x[order_[i]] = low ? 0.0 : tokens[i];
        if (low) u[(size_t)(i / HOP) * LOW + i % HOP] = tokens[i];
    }
    x = grid.inverse(std::move(x));
    const Vec r = low_uniform(x);
    const Vec d = series(c.f, r, nullptr, r);
    const Vec g = low_b(up_uniform(series(c.h, r, nullptr, r)));
    for (size_t i = 0; i < u.size(); i++) u[i] -= d[i];
    const Vec a = up_uniform(u), b = up_b(g);
    for (int i = 0; i < N; i++) x[i] += a[i] - b[i];
    return x;
}

} // namespace drumform
