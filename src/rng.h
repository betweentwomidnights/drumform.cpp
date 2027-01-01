// rng.h: the random streams the Python engine draws from, so a seed means the same hit here.
//   NumpyRng      numpy.random.default_rng(seed or [words]): PCG64 behind a SeedSequence
//   torch_randn   torch.randn on the CPU after torch.manual_seed(seed)
#pragma once

#include "common.h"

namespace drumform {

class NumpyRng {
public:
    explicit NumpyRng(std::initializer_list<uint64_t> entropy);

    uint64_t next64();
    uint32_t next32();
    double next_double() { return (double)(next64() >> 11) * (1.0 / 9007199254740992.0); }
    double normal();                 // standard_normal()
    float normal_f();                // standard_normal(dtype=float32)
    Vec normals(size_t n) { Vec v(n); for (auto& x : v) x = normal(); return v; }
    double uniform(double lo, double hi) { return lo + (hi - lo) * next_double(); }
    int sign() { return next32() >> 31 ? 1 : -1; } // choice([-1, 1])

private:
    struct U128 { uint64_t hi, lo; };
    void step();
    float next_float() { return (float)(next32() >> 8) * (1.0f / 16777216.0f); }
    U128 state_{}, inc_{};
    bool has32_ = false;
    uint32_t spare_ = 0;
};

// Exact for n >= 16 on x86 builds of PyTorch (the AVX2 kernel), and for n < 16 on any.
VecF torch_randn(uint64_t seed, size_t n);

} // namespace drumform
