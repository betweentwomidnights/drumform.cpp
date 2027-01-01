#include "signal.h"

#define POCKETFFT_CACHE_SIZE 48
#include "pocketfft_hdronly.h"

#include <numeric>

namespace drumform {

namespace pf = pocketfft;

CVec rfft(const double* x, size_t n, size_t nfft, bool ortho) {
    Vec pad;
    if (n < nfft) {
        pad.assign(nfft, 0.0);
        std::copy(x, x + n, pad.begin());
        x = pad.data();
    }
    CVec z(nfft / 2 + 1);
    pf::r2c<double>({ nfft }, { sizeof(double) }, { sizeof(Cplx) }, 0, pf::FORWARD, x, z.data(),
                    ortho ? 1.0 / std::sqrt((double)nfft) : 1.0);
    return z;
}

Vec irfft(const CVec& z, size_t n, bool ortho) {
    Vec x(n);
    pf::c2r<double>({ n }, { sizeof(Cplx) }, { sizeof(double) }, 0, pf::BACKWARD, z.data(), x.data(),
                    ortho ? 1.0 / std::sqrt((double)n) : 1.0 / (double)n);
    return x;
}

void fft(CVec& z, bool forward) {
    pf::c2c<double>({ z.size() }, { sizeof(Cplx) }, { sizeof(Cplx) }, { 0 }, forward ? pf::FORWARD : pf::BACKWARD,
                    z.data(), z.data(), forward ? 1.0 : 1.0 / (double)z.size());
}

static void dct(double* x, size_t width, size_t count, int type) {
    pf::dct<double>({ count, width }, { (ptrdiff_t)(width * sizeof(double)), sizeof(double) },
                    { (ptrdiff_t)(width * sizeof(double)), sizeof(double) }, { 1 }, type, x, x,
                    1.0 / std::sqrt(2.0 * (double)width), true);
}
void dct4(double* x, size_t width, size_t count) { dct(x, width, count, 4); }
Vec dct2(const Vec& x) { Vec y = x; dct(y.data(), y.size(), 1, 2); return y; }
Vec dct3(const Vec& x) { Vec y = x; dct(y.data(), y.size(), 1, 3); return y; }

// x[i] for i outside [0, n), by scipy.ndimage's rules.
static double at(const double* x, ptrdiff_t n, ptrdiff_t i, Edge edge) {
    if (i >= 0 && i < n) return x[i];
    switch (edge) {
        case Edge::Nearest: return x[i < 0 ? 0 : n - 1];
        case Edge::Constant: return 0.0;
        case Edge::Wrap: i %= n; return x[i < 0 ? i + n : i];
        case Edge::Reflect: break;
    }
    i %= 2 * n;
    if (i < 0) i += 2 * n;
    return x[i < n ? i : 2 * n - 1 - i];
}

static Vec extend(const double* x, size_t n, size_t left, size_t right, Edge edge) {
    Vec e(left + n + right);
    std::copy(x, x + n, e.begin() + left);
    for (size_t i = 0; i < left; i++) e[i] = at(x, (ptrdiff_t)n, (ptrdiff_t)i - (ptrdiff_t)left, edge);
    for (size_t i = 0; i < right; i++) e[left + n + i] = at(x, (ptrdiff_t)n, (ptrdiff_t)(n + i), edge);
    return e;
}

Vec gaussian(const double* x, size_t n, double sigma, Edge edge) {
    const int r = (int)(4.0 * sigma + 0.5);
    Vec w(r + 1);
    double total = 0;
    for (int i = 0; i <= r; i++) {
        w[i] = std::exp(-0.5 / (sigma * sigma) * i * i);
        total += i ? 2 * w[i] : w[i];
    }
    for (auto& v : w) v /= total;
    const Vec e = extend(x, n, r, r, edge);
    Vec y(n);
    for (size_t i = 0; i < n; i++) {
        const double* c = &e[i + r];
        double s = c[0] * w[0];
        for (int j = r; j > 0; j--) s += (c[-j] + c[j]) * w[j];
        y[i] = s;
    }
    return y;
}

Vec box(const double* x, size_t n, int size, Edge edge, int origin) {
    const int left = size / 2 + origin, right = size - 1 - size / 2 - origin;
    const Vec e = extend(x, n, left, right, edge);
    Vec y(n);
    double s = 0;
    for (int i = 0; i < size; i++) s += e[i];
    s /= size;
    y[0] = s;
    for (size_t i = 1; i < n; i++) y[i] = s += (e[i + size - 1] - e[i - 1]) / size;
    return y;
}

Vec maximum(const double* x, size_t n, int size, Edge edge) {
    const Vec e = extend(x, n, size / 2, size - 1 - size / 2, edge);
    Vec y(n);
    std::vector<size_t> q; // indices with decreasing values
    size_t head = 0;
    for (size_t i = 0; i < e.size(); i++) {
        while (q.size() > head && e[q.back()] <= e[i]) q.pop_back();
        q.push_back(i);
        if (q[head] + size <= i) head++;
        if (i + 1 >= (size_t)size) y[i + 1 - size] = e[q[head]];
    }
    return y;
}

double interp(double x, const double* xp, const double* fp, size_t n) {
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    const size_t j = std::upper_bound(xp, xp + n, x) - xp - 1;
    return (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) * (x - xp[j]) + fp[j];
}

Vec linspace(double a, double b, size_t n) {
    Vec v(n);
    const double step = (b - a) / (double)(n - 1);
    for (size_t i = 0; i < n; i++) v[i] = a + step * (double)i;
    v[n - 1] = b;
    return v;
}

Vec hanning(size_t n) {
    Vec w(n);
    for (size_t i = 0; i < n; i++) w[i] = 0.5 + 0.5 * std::cos(PI * (1.0 - (double)n + 2.0 * (double)i) / (double)(n - 1));
    return w;
}

static void biquad(const double* c, Vec& x) {
    double a = 0, b = 0;
    for (auto& v : x) {
        const double in = v;
        v = c[0] * in + a;
        a = c[1] * in - c[4] * v + b;
        b = c[2] * in - c[5] * v;
    }
}
Vec sosfilt(const double (*sos)[6], size_t sections, const Vec& x) {
    Vec y = x;
    for (size_t s = 0; s < sections; s++) biquad(sos[s], y);
    return y;
}
Vec sosfilt(const std::vector<std::array<double, 6>>& sos, const Vec& x) {
    Vec y = x;
    for (const auto& s : sos) biquad(s.data(), y);
    return y;
}
Vec both_ways(const double (*sos)[6], size_t sections, const Vec& x, size_t pad) {
    Vec y = x;
    y.resize(x.size() + pad, 0.0);
    y = sosfilt(sos, sections, y);
    std::reverse(y.begin(), y.end());
    y = sosfilt(sos, sections, y);
    std::reverse(y.begin(), y.end());
    y.resize(x.size());
    return y;
}

Vec fftconvolve(const Vec& a, const Vec& b) {
    const size_t n = a.size() + b.size() - 1;
    const size_t m = pf::detail::util::good_size_real(n + n % 2);
    const size_t len = m + m % 2; // c2r needs an even length here
    CVec z = rfft(a, len);
    const CVec w = rfft(b, len);
    for (size_t i = 0; i < z.size(); i++) z[i] *= w[i];
    Vec y = irfft(z, len);
    y.resize(n);
    return y;
}

Vec solve_toeplitz(const Vec& c, const Vec& b) {
    // Levinson recursion for a symmetric positive definite matrix.
    const size_t n = b.size();
    Vec f(n, 0.0), g(n), x(n, 0.0);
    f[0] = 1.0 / c[0];
    x[0] = b[0] / c[0];
    for (size_t m = 1; m < n; m++) {
        double ef = 0, ex = 0;
        for (size_t i = 0; i < m; i++) ef += c[m - i] * f[i];
        for (size_t i = 0; i < m; i++) ex += c[m - i] * x[i];
        const double d = 1.0 / (1.0 - ef * ef);
        f[m] = 0;
        for (size_t i = 0; i <= m; i++) g[i] = d * (f[i] - ef * f[m - i]);
        std::swap(f, g); // f is the forward vector, its reverse the backward one
        const double k = b[m] - ex;
        for (size_t i = 0; i <= m; i++) x[i] += k * f[m - i];
    }
    return x;
}

Vec analytic_imag(const Vec& x, size_t nfft) {
    const CVec z = rfft(x, nfft);
    CVec a(nfft, 0.0);
    a[0] = z[0];
    a[nfft / 2] = z[nfft / 2];
    for (size_t i = 1; i < nfft / 2; i++) a[i] = 2.0 * z[i];
    fft(a, false);
    Vec y(x.size());
    for (size_t i = 0; i < y.size(); i++) y[i] = a[i].imag();
    return y;
}

std::vector<int> find_peaks(const Vec& x, double height, int distance) {
    std::vector<int> p;
    for (size_t i = 1; i + 1 < x.size();) {
        if (x[i - 1] < x[i]) {
            size_t j = i + 1;
            while (j + 1 < x.size() && x[j] == x[i]) j++;
            if (x[j] < x[i]) {
                const int mid = (int)((i + j - 1) / 2);
                if (x[mid] >= height) p.push_back(mid);
                i = j;
            }
        }
        i++;
    }
    std::vector<int> order(p.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return x[p[a]] < x[p[b]]; });
    std::vector<char> keep(p.size(), 1);
    for (size_t i = order.size(); i-- > 0;) {
        const int j = order[i];
        if (!keep[j]) continue;
        for (int k = j - 1; k >= 0 && p[j] - p[k] < distance; k--) keep[k] = 0;
        for (size_t k = j + 1; k < p.size() && p[k] - p[j] < distance; k++) keep[k] = 0;
    }
    std::vector<int> out;
    for (size_t i = 0; i < p.size(); i++) if (keep[i]) out.push_back(p[i]);
    return out;
}

void solve4(double a[4][4], double* b, int n) {
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++) if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
        for (int k = 0; k < n; k++) std::swap(a[c][k], a[p][k]);
        std::swap(b[c], b[p]);
        for (int r = c + 1; r < n; r++) {
            const double f = a[r][c] / a[c][c];
            for (int k = c; k < n; k++) a[r][k] -= f * a[c][k];
            b[r] -= f * b[c];
        }
    }
    for (int r = n; r-- > 0;) {
        for (int k = r + 1; k < n; k++) b[r] -= a[r][k] * b[k];
        b[r] /= a[r][r];
    }
}

// A Kaiser-windowed sinc with soxr HQ's published targets: flat to 91.4% of the lower Nyquist,
// 120 dB down by 100% of it. The kernel is tabulated finely enough for cubic interpolation.
Vec resample(const Vec& x, double ratio) { return std::move(resample(std::vector<Vec>{ x }, ratio)[0]); }
std::vector<Vec> resample(const std::vector<Vec>& channels, double ratio) {
    const size_t length = channels[0].size();
    const double low = std::min(1.0, 1.0 / ratio);      // the lower rate, relative to the input's
    const double pass = 0.9136, att = 126.0, beta = 0.1102 * (att - 8.7);
    const double cutoff = 0.5 * (1.0 + pass) * low;     // relative to the input's Nyquist
    const double half = 0.5 * ((att - 7.95) / (2.285 * PI * (1.0 - pass) * low)) + 1.0;
    const int steps = 512, cells = (int)std::ceil(half) * steps;
    auto bessel = [](double v) {
        double s = 1, t = 1;
        for (int k = 1; k < 60; k++) s += t *= sq(v / (2.0 * k));
        return s;
    };
    Vec table(cells + 4);
    const double scale = 1.0 / bessel(beta);
    for (int i = -1; i < cells + 3; i++) {
        const double t = (double)i / steps, u = t / half;
        const double s = t == 0 ? cutoff : std::sin(PI * cutoff * t) / (PI * t);
        table[i + 1] = std::fabs(u) < 1 ? s * bessel(beta * std::sqrt(1 - u * u)) * scale : 0.0;
    }
    // Ratios of sample rates repeat after a few hundred outputs, so those kernels are kept.
    size_t period = 0;
    for (size_t q = 1; q <= 1000 && !period; q++) if (std::fabs(q * ratio - std::round(q * ratio)) < 1e-9) period = q;
    const int reach = (int)std::floor(half), taps = 2 * reach + 2;
    Vec kernels(taps * std::max<size_t>(1, period));
    std::vector<char> ready(std::max<size_t>(1, period), 0);
    const size_t n = (size_t)std::llround((double)length / ratio);
    std::vector<Vec> y(channels.size(), Vec(n));
    for (size_t i = 0; i < n; i++) {
        const double pos = period ? (double)(i / period) * std::round(period * ratio) + (double)(i % period) * ratio : (double)i * ratio;
        const ptrdiff_t first = (ptrdiff_t)std::floor(pos) - reach;
        double* w = &kernels[(period ? i % period : 0) * taps];
        if (!period || !ready[i % period]) {
            for (int k = 0; k < taps; k++) {
                const double t = std::fabs(pos - (double)(first + k)) * steps;
                const int j = (int)t;
                if (j >= cells) { w[k] = 0; continue; }
                const double f = t - j, *p = &table[j];
                const double c1 = 0.5 * (p[2] - p[0]), c2 = p[0] - 2.5 * p[1] + 2 * p[2] - 0.5 * p[3];
                const double c3 = 0.5 * (p[3] - p[0]) + 1.5 * (p[1] - p[2]);
                w[k] = ((c3 * f + c2) * f + c1) * f + p[1];
            }
            if (period) ready[i % period] = 1;
        }
        const int a = (int)std::max<ptrdiff_t>(0, -first), b = (int)std::min<ptrdiff_t>(taps, (ptrdiff_t)length - first);
        for (size_t c = 0; c < channels.size(); c++) {
            const double* in = channels[c].data() + (first + a);
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int k = a;
            for (; k + 4 <= b; k += 4, in += 4) s0 += in[0] * w[k], s1 += in[1] * w[k + 1], s2 += in[2] * w[k + 2], s3 += in[3] * w[k + 3];
            for (; k < b; k++, in++) s0 += in[0] * w[k];
            y[c][i] = s0 + s1 + s2 + s3;
        }
    }
    return y;
}

} // namespace drumform
