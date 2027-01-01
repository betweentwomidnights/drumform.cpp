// grid.h: the lapped cosine grids (drumform/dsp/basis_grid.py, basis_codec.py, basis_anchor.py).
#pragma once

#include "signal.h"

namespace drumform {

// One mirrored rotation per sample pair at each block edge, then a DCT-IV per block.
class Grid {
public:
    explicit Grid(std::vector<int> widths);
    static const Grid& uniform();   // 256 blocks of 128
    Vec forward(Vec x) const { fold(x, 1); transform(x); return x; }
    Vec inverse(Vec x) const { transform(x); fold(x, -1); return x; }

    std::vector<int> widths;
    size_t n = 0;
    Vec freq, center;               // per coefficient: Hz, and the block's middle sample

private:
    void fold(Vec& x, double sign) const;
    void transform(Vec& x) const;
    struct Run { size_t start; int width, count; };
    std::vector<Run> runs_;
    std::vector<int> left_, right_;
    Vec cos_, sin_;
};

// An instrument's own time partition above 1.4 kHz over the uniform grid's bass. Tokens are T rows of
// HOP channels; the first LOW are always the uniform grid's.
//
// The bass of the two grids spans different subspaces. Python rotates one onto the other with two
// 2048 x 2048 matrices, f(CC') and h(CC')C for the cross matrix C, found by an SVD that it caches on
// disk. All cosines between the subspaces are above 0.70, so f and h are short Chebyshev series in
// CC' and the rotation needs only a few more transforms: no matrices, no cache.
class Member {
public:
    explicit Member(Instrument k);
    static const Member& get(Instrument k);
    Vec forward(const Vec& wave) const;
    Vec inverse(const Vec& tokens) const;
    bool long_blocks() const;       // kick, hat and cymbal end in blocks of 4096 or more

    Grid grid;

private:
    Vec low_b(const Vec& wave) const;
    Vec up_b(const Vec& low) const;
    // Sum of T_j(CC') (a[j] u + b[j] v), by Clenshaw's recurrence.
    Vec series(const double* a, const Vec& u, const double* b, const Vec& v) const;
    std::vector<int> order_;
};

Vec low_uniform(const Vec& wave);   // the LOW bass coefficients of each hop
Vec up_uniform(const Vec& low);     // and back to a wave
Vec bass_part(const Vec& wave);     // project onto them
Vec treble_part(const Vec& wave);   // the rest

} // namespace drumform
