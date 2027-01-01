#include "rng.h"
#include "tables_generated.h"

#include <cstring>
#include <random>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace drumform {

static uint64_t mul64(uint64_t a, uint64_t b, uint64_t& hi) {
#if defined(_MSC_VER) && defined(_M_X64)
    return _umul128(a, b, &hi);
#elif defined(_MSC_VER)
    hi = __umulh(a, b);
    return a * b;
#else
    const unsigned __int128 p = (unsigned __int128)a * b;
    hi = (uint64_t)(p >> 64);
    return (uint64_t)p;
#endif
}

NumpyRng::NumpyRng(std::initializer_list<uint64_t> entropy) {
    // numpy.random.SeedSequence with a pool of four words.
    std::vector<uint32_t> words;
    for (uint64_t e : entropy) {
        words.push_back((uint32_t)e);
        if (e >> 32) words.push_back((uint32_t)(e >> 32));
    }
    uint32_t pool[4], hash = 0x43b0d7e5u;
    auto hashmix = [&hash](uint32_t v) {
        v ^= hash;
        hash *= 0x931e8875u;
        v *= hash;
        return v ^ (v >> 16);
    };
    auto mix = [](uint32_t x, uint32_t y) {
        const uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y;
        return r ^ (r >> 16);
    };
    for (size_t i = 0; i < 4; i++) pool[i] = hashmix(i < words.size() ? words[i] : 0);
    for (int s = 0; s < 4; s++)
        for (int d = 0; d < 4; d++)
            if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    for (size_t s = 4; s < words.size(); s++)
        for (int d = 0; d < 4; d++) pool[d] = mix(pool[d], hashmix(words[s]));

    uint32_t out[8];
    hash = 0x8b51f9ddu;
    for (int i = 0; i < 8; i++) {
        uint32_t v = pool[i % 4] ^ hash;
        hash *= 0x58f38dedu;
        v *= hash;
        out[i] = v ^ (v >> 16);
    }
    uint64_t s[4];
    for (int i = 0; i < 4; i++) s[i] = (uint64_t)out[2 * i] | (uint64_t)out[2 * i + 1] << 32;

    // pcg64_srandom: state = 0, inc = 2 * seq + 1, step, add the seed, step.
    inc_ = { s[2] << 1 | s[3] >> 63, s[3] << 1 | 1 };
    state_ = { 0, 0 };
    step();
    const uint64_t lo = state_.lo + s[1];
    state_.hi += s[0] + (lo < s[1]);
    state_.lo = lo;
    step();
}

void NumpyRng::step() {
    const uint64_t mh = 2549297995355413924ULL, ml = 4865540595714422341ULL;
    uint64_t hi;
    uint64_t lo = mul64(state_.lo, ml, hi);
    hi += state_.hi * ml + state_.lo * mh;
    lo += inc_.lo;
    hi += inc_.hi + (lo < inc_.lo);
    state_ = { hi, lo };
}

uint64_t NumpyRng::next64() {
    step();
    const uint64_t x = state_.hi ^ state_.lo;
    const unsigned r = (unsigned)(state_.hi >> 58);
    return x >> r | x << ((64 - r) & 63);
}

uint32_t NumpyRng::next32() {
    if (has32_) {
        has32_ = false;
        return spare_;
    }
    const uint64_t v = next64();
    has32_ = true;
    spare_ = (uint32_t)(v >> 32);
    return (uint32_t)v;
}

double NumpyRng::normal() {
    using namespace tables;
    const double R = 3.6541528853610087963519472518, INV = 0.27366123732975827203338247596;
    for (;;) {
        uint64_t r = next64();
        const int idx = (int)(r & 0xff);
        r >>= 8;
        const bool negative = r & 1;
        const uint64_t rabs = (r >> 1) & 0x000fffffffffffffULL;
        double x = (double)rabs * wi_double[idx];
        if (negative) x = -x;
        if (rabs < ki_double[idx]) return x;
        if (idx == 0) {
            for (;;) {
                const double xx = -INV * std::log1p(-next_double());
                const double yy = -std::log1p(-next_double());
                if (yy + yy > xx * xx) return (rabs >> 8) & 1 ? -(R + xx) : R + xx;
            }
        } else if ((fi_double[idx - 1] - fi_double[idx]) * next_double() + fi_double[idx] < std::exp(-0.5 * x * x)) {
            return x;
        }
    }
}

float NumpyRng::normal_f() {
    using namespace tables;
    const float R = 3.6541528853610087963519472518f, INV = 0.27366123732975827203338247596f;
    for (;;) {
        const uint32_t r = next32();
        const int idx = (int)(r & 0xff);
        const bool negative = (r >> 8) & 1;
        const uint32_t rabs = (r >> 9) & 0x007fffffu;
        float x = (float)rabs * wi_float[idx];
        if (negative) x = -x;
        if (rabs < ki_float[idx]) return x;
        if (idx == 0) {
            for (;;) {
                const float xx = -INV * std::log1p(-next_float());
                const float yy = -std::log1p(-next_float());
                if (yy + yy > xx * xx) return (rabs >> 8) & 1 ? -(R + xx) : R + xx;
            }
        } else if ((fi_float[idx - 1] - fi_float[idx]) * next_float() + fi_float[idx] < std::exp(-0.5 * x * x)) {
            return x;
        }
    }
}

// ---- torch.randn -----------------------------------------------------------------------------
// PyTorch fills 16 values at a time with a vectorized Box-Muller whose log, sin and cos are the
// Cephes single-precision polynomials. Scalar copies of them give the same floats.

static float cephes_log(float x) {
    uint32_t bits;
    x = std::max(x, 1.17549435e-38f);
    std::memcpy(&bits, &x, 4);
    float e = (float)((int)(bits >> 23) - 0x7f) + 1.0f;
    bits = (bits & ~0x7f800000u) | 0x3f000000u; // mantissa in [0.5, 1)
    std::memcpy(&x, &bits, 4);
    const float tmp = x < 0.707106781186547524f ? x : 0.0f;
    if (x < 0.707106781186547524f) e -= 1.0f;
    x = x - 1.0f;
    x = x + tmp;
    const float z = x * x;
    float y = 7.0376836292E-2f;
    for (float c : { -1.1514610310E-1f, 1.1676998740E-1f, -1.2420140846E-1f, 1.4249322787E-1f,
                     -1.6668057665E-1f, 2.0000714765E-1f, -2.4999993993E-1f, 3.3333331174E-1f }) {
        y = y * x;
        y = y + c;
    }
    y = y * x;
    y = y * z;
    float t = e * -2.12194440e-4f;
    y = y + t;
    t = z * 0.5f;
    y = y - t;
    t = e * 0.693359375f;
    x = x + y;
    return x + t;
}

static void cephes_sincos(float x, float& s, float& c) {
    bool neg_sin = std::signbit(x);
    x = std::fabs(x);
    float y = x * 1.27323954473516f; // 4/pi
    uint32_t j = (uint32_t)(int32_t)y;
    j = (j + 1) & ~1u;
    y = (float)(int32_t)j;
    if (j & 4) neg_sin = !neg_sin;
    const bool neg_cos = !((j - 2) & 4);
    const bool swap = (j & 2) != 0;
    x = x + y * -0.78515625f;
    x = x + y * -2.4187564849853515625e-4f;
    x = x + y * -3.77489497744594108e-8f;
    const float z = x * x;
    float p = 2.443315711809948E-005f;
    p = p * z;
    p = p + -1.388731625493765E-003f;
    p = p * z;
    p = p + 4.166664568298827E-002f;
    p = p * z;
    p = p * z;
    p = p - z * 0.5f;
    p = p + 1.0f;
    float q = -1.9515295891E-4f;
    q = q * z;
    q = q + 8.3321608736E-3f;
    q = q * z;
    q = q + -1.6666654611E-1f;
    q = q * z;
    q = q * x;
    q = q + x;
    s = swap ? p : q;
    c = swap ? q : p;
    if (neg_sin) s = -s;
    if (neg_cos) c = -c;
}

static void fill16(float* d) {
    for (int j = 0; j < 8; j++) {
        const float u1 = 1.0f - d[j], u2 = d[j + 8];
        const float radius = std::sqrt(-2.0f * cephes_log(u1));
        float s, c;
        cephes_sincos(6.28318530717958647692f * u2, s, c);
        d[j] = radius * c;
        d[j + 8] = radius * s;
    }
}

VecF torch_randn(uint64_t seed, size_t n) {
    std::mt19937 g((uint32_t)seed);
    VecF x(n);
    if (n >= 16) {
        auto uniform = [&g] { return (float)(g() & 0xffffffu) * (1.0f / 16777216.0f); };
        for (auto& v : x) v = uniform();
        for (size_t i = 0; i + 16 <= n; i += 16) fill16(&x[i]);
        if (n % 16) {
            for (size_t i = n - 16; i < n; i++) x[i] = uniform();
            fill16(&x[n - 16]);
        }
        return x;
    }
    auto uniform = [&g] {
        const uint64_t hi = g(), lo = g();
        return (double)((hi << 32 | lo) & ((1ULL << 53) - 1)) * (1.0 / 9007199254740992.0);
    };
    bool spare = false;
    double next = 0;
    for (auto& v : x) {
        if (spare) {
            v = (float)next;
            spare = false;
            continue;
        }
        const double u1 = uniform(), u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log1p(-u2)), theta = 2.0 * PI * u1;
        next = r * std::sin(theta);
        spare = true;
        v = (float)(r * std::cos(theta));
    }
    return x;
}

} // namespace drumform
