// engine.h: requests to hits, reusing every stage that did not change (drumform/engine.py).
#pragma once

#include "detail.h"
#include "drumform.h"
#include "prompt.h"
#include "sculpt.h"

#include <memory>

namespace drumform {

struct Hit {
    Audio audio;
    Plan plan;
    std::array<double, EDGES> times{};
    std::array<double, TONES> levels{};
    Pitch pitch;
    std::vector<std::string> limited;
    std::shared_ptr<const Sculptor> sculptor; // the hit before the edits below
};

// Timing, tone and transposition, the edits that need no network. Fills in the audio from the sculptor.
void edit(Hit& hit, const drumform_request& r);

// core._noise: the generator's starting state for a seed.
VecF body_noise(uint32_t seed);

class Engine {
public:
    Engine(const std::string& model, const std::string& device, int threads) : nets(model, device, threads), reader(nets) {}
    Plan plan(const drumform_request& r); // what render would use
    Hit render(const drumform_request& r); // on the CPU from then on, when the GPU cannot and the device was left open
    // Core.draw: physical fields for a hit. style may be empty.
    Fields draw(Instrument k, uint32_t seed, const Dials& z, const VecF& style, const VecF& offset, const VecF& shift);

    Nets nets;
    Reader reader;

private:
    void check(const drumform_request& r) const;
    Hit attempt(const drumform_request& r);
    struct Cache { // one per instrument, so a kit's pads do not evict each other
        std::string body_key, finish_key;
        Vec mono;
        Pitch pitch;
        std::shared_ptr<const Sculptor> sculptor;
    };
    std::array<Cache, INSTRUMENTS> caches_;
};

// Throws std::invalid_argument with a message for the user.
void validate(const drumform_request& r);
Detail detail_of(const drumform_request& r);
TailMode tail_of(const drumform_request& r);
std::string preset_json(const drumform_request& r, const Plan& plan, const std::string& model);

} // namespace drumform
