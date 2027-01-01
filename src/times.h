// times.h: attack, body and decay have to come in that order, and they share one time line.
#pragma once

#include "common.h"

namespace drumform {

struct Times {
    static constexpr double GAP = 0.02; // in octaves of time, about 1.4 percent
    std::array<double, 3> center{}, scale{}; // log2 of ms after the strike is center + scale * value

    static double last() { return std::log2((N - 1024 - PREROLL) * 1000.0 / RATE); }
    double ms(int i, double z) const { return std::exp2(center[i] + scale[i] * z); }

    // Moves held values, from -3 to 3, to the closest ones that can go together. The moved one pushes the
    // others. Without one, the earliest does, so the same values always give the same times.
    void fit(const std::array<bool, 3>& held, float* z, int moved = -1) const {
        double lo[3], hi[3], t[3];
        for (int i = 0; i < 3; i++) lo[i] = std::max(std::max(center[i] - 3 * scale[i], 0.0), i ? lo[i - 1] + GAP : 0.0);
        for (int i = 2; i >= 0; i--) hi[i] = std::min(std::min(center[i] + 3 * scale[i], last()), i < 2 ? hi[i + 1] - GAP : 1e300);
        for (int i = 0; i < 3; i++) t[i] = clamp(center[i] + scale[i] * z[i], lo[i], hi[i]);
        if (moved < 0) for (moved = 0; moved < 2 && !held[moved];) moved++;
        for (int i = moved + 1, from = moved; i < 3; i++)
            if (held[i]) t[i] = std::max(t[i], t[from] + GAP * (i - from)), from = i;
        for (int i = moved - 1, from = moved; i >= 0; i--)
            if (held[i]) t[i] = std::min(t[i], t[from] - GAP * (from - i)), from = i;
        for (int i = 0; i < 3; i++) {
            if (!held[i] || std::fabs(t[i] - center[i] - scale[i] * z[i]) < 1e-9) continue;
            z[i] = (float)clamp((t[i] - center[i]) / scale[i], -3, 3);
        }
    }
};

} // namespace drumform
