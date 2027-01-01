// finish.h: from the mono prefix to the finished stereo hit (drumform/finish).
#pragma once

#include "nets.h"
#include "signal.h"

namespace drumform {

enum class TailMode { Fixed, Natural, Motion };

using Audio = std::vector<Vec>; // one or two channels of equal length
inline double peak(const Audio& a) {
    double m = 0;
    for (const auto& c : a) m = std::max(m, peak(c));
    return m;
}

struct Pitch { double source = 0, target = 0, output = 0, shift = 0; int hold_ms = 0; };

// continuation.complete(stabilize=True) and guard: the prefix continued to two seconds.
Vec complete(Nets& nets, const Vec& prefix, Instrument k, uint64_t seed);
Vec extend(const Vec& mid, uint64_t seed, bool drift); // cymbal.extend, or motion.motion_decay with drift
Vec tune(const Vec& mid, double hz, Pitch& info);      // kick.adjust_pitch
// stereo.render or render_extended with bass_guard. width is the side's share of the energy.
Audio widen(const Nets& nets, const Vec& mid, Instrument k, double width, uint64_t seed);
// Finisher.render. hz 0 leaves the pitch alone.
Audio finish(Nets& nets, const Vec& prefix, Instrument k, uint64_t seed, double width, double hz, TailMode tail, Pitch& pitch);

} // namespace drumform
