// detail.h: the transient and treble passes over the mono prefix (drumform/finish, decode side).
#pragma once

#include "body.h"
#include "nets.h"

namespace drumform {

enum class Detail { Plain, Micro, Needle, Bridge, Filament, Lens };

// Decode the generator's fields to the finished mono prefix (Decoder.render).
Vec decode(Nets& nets, Instrument k, uint64_t seed, const Fields& f, Detail detail, bool dips);

Vec remove_rings(const Vec& wave); // dips.apply

} // namespace drumform
