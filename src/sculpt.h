// sculpt.h: edits to a finished hit: timing, tone and playback pitch (finish/sculpt.py, tuning.py).
#pragma once

#include "finish.h"

namespace drumform {

constexpr int EDGES = 3, TONES = 4; // attack, body, decay; bass, low_mid, upper_mid, air
struct Edits {
    std::array<double, EDGES> times{ -1, -1, -1 };  // ms after the strike, negative to leave alone
    std::array<double, TONES> tone{};               // dB of change, when `levels` is false
    std::array<double, TONES> levels{};             // absolute band balance in dB
    bool absolute = false;
    double side_db = 0;
    bool link = true;                               // hold the other measurements while one moves
};
struct Limits { bool envelope = false; std::array<bool, TONES> filter{}, clipped{}; };

class Sculptor {
public:
    explicit Sculptor(Audio hit);
    Audio render(const Edits& e, Limits& limits) const;
    const Audio& hit() const { return x_; }
    std::array<double, EDGES> times;  // ms
    std::array<double, TONES> levels; // dB

private:
    Audio x_;
    Vec power_;
    std::array<int, EDGES> marks_;
    std::array<double, TONES * TONES> jac_;
};

Audio transpose(const Audio& x, double semitones, bool keep_envelope); // tuning.audition

} // namespace drumform
