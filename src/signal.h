// signal.h: FFTs and the SciPy/NumPy array routines the engine relies on, with the same edge rules.
#pragma once

#include "common.h"

namespace drumform {

// norm="ortho" when ortho is set, otherwise unscaled forward and 1/n inverse.
CVec rfft(const double* x, size_t n, size_t nfft, bool ortho = false);
inline CVec rfft(const Vec& x, bool ortho = false) { return rfft(x.data(), x.size(), x.size(), ortho); }
inline CVec rfft(const Vec& x, size_t nfft, bool ortho = false) { return rfft(x.data(), x.size(), nfft, ortho); }
inline CVec rfft(const Vec& x, int nfft, bool ortho = false) { return rfft(x, (size_t)nfft, ortho); }
Vec irfft(const CVec& z, size_t n, bool ortho = false);
void fft(CVec& z, bool forward); // the inverse is scaled by 1/n
void dct4(double* x, size_t width, size_t count); // orthonormal, in place, one per row
Vec dct2(const Vec& x);
Vec dct3(const Vec& x); // the inverse of dct2

enum class Edge { Reflect, Nearest, Constant, Wrap };
Vec gaussian(const double* x, size_t n, double sigma, Edge edge = Edge::Reflect);
inline Vec gaussian(const Vec& x, double sigma, Edge edge = Edge::Reflect) { return gaussian(x.data(), x.size(), sigma, edge); }
Vec box(const double* x, size_t n, int size, Edge edge = Edge::Reflect, int origin = 0);
inline Vec box(const Vec& x, int size, Edge edge = Edge::Reflect, int origin = 0) { return box(x.data(), x.size(), size, edge, origin); }
Vec maximum(const double* x, size_t n, int size, Edge edge = Edge::Reflect);
inline Vec maximum(const Vec& x, int size, Edge edge = Edge::Reflect) { return maximum(x.data(), x.size(), size, edge); }

// Run fn(row) -> Vec along the other axis of a rows x cols array.
template <class F> void along_rows(Vec& a, size_t cols, F fn) {
    for (size_t r = 0; r * cols < a.size(); r++) {
        const Vec y = fn(Vec(a.begin() + r * cols, a.begin() + (r + 1) * cols));
        std::copy(y.begin(), y.end(), a.begin() + r * cols);
    }
}
template <class F> void along_columns(Vec& a, size_t cols, F fn) {
    const size_t rows = a.size() / cols;
    Vec c(rows);
    for (size_t k = 0; k < cols; k++) {
        for (size_t r = 0; r < rows; r++) c[r] = a[r * cols + k];
        const Vec y = fn(c);
        for (size_t r = 0; r < rows; r++) a[r * cols + k] = y[r];
    }
}

double interp(double x, const double* xp, const double* fp, size_t n); // np.interp, xp ascending
Vec linspace(double a, double b, size_t n);
Vec hanning(size_t n); // symmetric
Vec sosfilt(const double (*sos)[6], size_t sections, const Vec& x);
Vec sosfilt(const std::vector<std::array<double, 6>>& sos, const Vec& x);
// Filter forward with `pad` zeros appended, then backward, both from rest. Returns x.size() samples.
Vec both_ways(const double (*sos)[6], size_t sections, const Vec& x, size_t pad);
Vec fftconvolve(const Vec& a, const Vec& b);
Vec solve_toeplitz(const Vec& c, const Vec& b); // symmetric, first column c
Vec analytic_imag(const Vec& x, size_t nfft);   // hilbert(x, nfft).imag[:len(x)]
std::vector<int> find_peaks(const Vec& x, double height, int distance);
void solve4(double a[4][4], double* b, int n); // in place, partial pivoting

// Band-limited playback rate change: output sample i reads the input at i * ratio.
Vec resample(const Vec& x, double ratio);
std::vector<Vec> resample(const std::vector<Vec>& channels, double ratio); // of equal length

} // namespace drumform
