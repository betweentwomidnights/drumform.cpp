// body.h: from the generator's fields to a mono prefix (drumform/dsp).
#pragma once

#include "grid.h"

namespace drumform {

// T rows of FIELDS floats: signed bass 0-7, band dB 8-21, micro-time dB 22-29, atlas time maps 30-39,
// atlas line maps 40-49, bass curve 50.
using Fields = VecF;
inline float field(const Fields& f, int t, int c) { return f[(size_t)t * FIELDS + c]; }

constexpr int TREBLE_BANDS = 10;
extern const int BAND_CUTS[TREBLE_BANDS + 1];  // over the 120 treble coefficients
extern const int LINE_WIDTHS[TREBLE_BANDS];    // FFT bins per cell
extern const int BAND_OF[DETAIL];              // treble coefficient -> band
extern const int LOW_BAND[LOW];                // bass coefficient -> band

inline double level_gain(double db) { return std::pow(10.0, clamp(db, -100.0, 70.0) * 0.05); }

// Scale each hop's ten treble groups to unit RMS, leaving floor-level groups alone.
// band(t, j) is the group's level in dB. x is T rows of DETAIL values.
template <class F> void unit_groups(Vec& x, F band) {
    for (int t = 0; t < T; t++)
        for (int j = 0; j < TREBLE_BANDS; j++) {
            double* v = &x[(size_t)t * DETAIL + BAND_CUTS[j]];
            const int n = BAND_CUTS[j + 1] - BAND_CUTS[j];
            const double power = dot(v, v, n);
            if (band(t, j) > -99.99 && power > 1e-20) {
                const double g = std::sqrt(n / power);
                for (int i = 0; i < n; i++) v[i] *= g;
            }
        }
}

Vec synthesize(Instrument k, const Fields& f, uint64_t seed);        // decode.synthesize(refine=True)
Vec bass_curve(const Vec& wave, const Fields& f, double amount = 1.0, int protect = 0, int fade = 0); // bass.apply_db
Vec unit(const Vec& wave);                                           // unit energy, rounded to float32

// Grid of the first 16 hops, for the two attack passes.
constexpr int ATTACK_HOPS = 16, ATTACK = ATTACK_HOPS * HOP;
const Grid& attack_grid();
Vec restore(const Vec& base, const Vec& proposed); // proposed directions on base's treble radii, rows of HOP
Vec apply_micro(const Vec& wave, const Fields& f);                 // attack.apply_micro(steps=1)
Vec onset_gate(const Vec& wave);                                   // boundary_hit.gate

std::array<float, 12> analyze(const Vec& mid);                      // controls.analyze of a mono signal

} // namespace drumform
