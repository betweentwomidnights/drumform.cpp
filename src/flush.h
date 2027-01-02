// flush.h: counts numbers below 1e-308 as zero while it exists, on the thread that made it. Filter tails
// fade into them, and processors take far longer over those. From Sebastien Larivee's Drumform Studio.
#pragma once

#include <cstdint>

#if defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

namespace drumform {

class FlushTiny {
public:
    FlushTiny() : before_(get()) { set(before_ | BITS); }
    ~FlushTiny() { set(before_); } // the host may want its own mode back
    FlushTiny(const FlushTiny&) = delete;
    FlushTiny& operator=(const FlushTiny&) = delete;

private:
#if defined(__SSE2__) || defined(_M_X64)
    static constexpr uint64_t BITS = 0x8040; // flush to zero, and denormals are zero
    static uint64_t get() { return _mm_getcsr(); }
    static void set(uint64_t v) { _mm_setcsr((unsigned)v); }
#elif defined(_M_ARM64)
    static constexpr uint64_t BITS = 1ull << 24; // FZ
    static uint64_t get() { return (uint64_t)_ReadStatusReg(ARM64_FPCR); }
    static void set(uint64_t v) { _WriteStatusReg(ARM64_FPCR, (__int64)v); }
#elif defined(__aarch64__)
    static constexpr uint64_t BITS = 1ull << 24; // FZ
    static uint64_t get() { uint64_t v; __asm__ __volatile__("mrs %0, fpcr" : "=r"(v)); return v; }
    static void set(uint64_t v) { __asm__ __volatile__("msr fpcr, %0" : : "r"(v)); }
#else
    static constexpr uint64_t BITS = 0;
    static uint64_t get() { return 0; }
    static void set(uint64_t) {}
#endif
    uint64_t before_;
};

} // namespace drumform
