// common.h: shared types and constants.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace drumform {

constexpr double PI = 3.14159265358979323846;
constexpr int RATE = 44100;
constexpr int FRAMES = 88200;   // two seconds
constexpr int PREROLL = 256;    // samples before the strike
constexpr int N = 32768;        // the generated prefix
constexpr int HOP = 128;
constexpr int T = 256;          // hops in the prefix
constexpr int LOW = 8;          // signed bass coefficients per hop
constexpr int DETAIL = HOP - LOW;
constexpr int BODY = 30;        // 8 signed, 14 band levels, 8 micro-time levels
constexpr int FIELDS = 51;      // BODY + 20 atlas maps + the bass curve

enum Instrument { KICK, SNARE, CLAP, HAT, CYMBAL, PERC, INSTRUMENTS };
extern const char* const CLASSES[INSTRUMENTS];

using Vec = std::vector<double>;
using VecF = std::vector<float>;
using Cplx = std::complex<double>;
using CVec = std::vector<Cplx>;

inline double sq(double x) { return x * x; }
inline double clamp(double x, double lo, double hi) { return x < lo ? lo : x > hi ? hi : x; }
inline double db10(double x) { return std::pow(10.0, x / 10.0); }
inline double db20(double x) { return std::pow(10.0, x / 20.0); }

inline double dot(const double* a, const double* b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
inline double dot(const Vec& a, const Vec& b) { return dot(a.data(), b.data(), a.size()); }
inline double norm(const Vec& a) { return std::sqrt(dot(a, a)); }
inline double peak(const double* a, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; i++) m = std::max(m, std::fabs(a[i]));
    return m;
}
inline double peak(const Vec& a) { return peak(a.data(), a.size()); }
inline bool finite(const Vec& a) {
    for (double v : a) if (!std::isfinite(v)) return false;
    return true;
}
inline double median(Vec v) {
    const size_t n = v.size(), m = n / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    if (n % 2) return v[m];
    return 0.5 * (v[m] + *std::max_element(v.begin(), v.begin() + m));
}

} // namespace drumform
