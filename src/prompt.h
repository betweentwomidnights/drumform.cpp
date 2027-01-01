// prompt.h: from a request to the generator's inputs (drumform/prompts).
#pragma once

#include "nets.h"
#include "times.h"

#include <list>

namespace drumform {

constexpr int CONTROLS = 12; // width, number 3, is set apart from the others
enum Control { ATTACK_TIME, BODY_TIME, DECAY_TIME, WIDTH, BASS, LOW_MID, UPPER_MID, AIR, RING, PITCH, RESONANCE, CREST };
extern const char* const CONTROL_NAMES[CONTROLS];
using Dials = std::array<float, CONTROLS>;

struct Request {
    Instrument instrument = KICK;
    std::string prompt;
    uint32_t seed = 0;
    double amount = 1, suggest = 0.65; // how far the prompt moves the timbre, and the controls
    double hz = 0;                     // a kick's target pitch, 0 for none
    std::array<bool, CONTROLS> held{}; // explicit controls, in standard deviations
    Dials knobs{};
    bool frozen = false;               // take every other control from `base`
    Dials base{};
};

struct Plan {
    Dials z{}, proposal{};   // the controls in use, and before explicit edits
    VecF offset, shift;      // 704 style biases and 64 timbre values
    std::array<Vec, 3> color; // 2 x times x bands dB for each of the three resolutions
    double strength = 0;
    std::vector<std::string> cues, unmatched, notes; // what the prompt was taken to mean
};

// color.apply: the prompt's time-frequency edit of the mono prefix.
Vec colorize(const Vec& wave, const Plan& p);

class Reader {
public:
    explicit Reader(Nets& nets);
    Plan plan(const Request& r);
    void clear() { proposals_.clear(); }
    double center(Instrument k, int c) const { return center_[k * CONTROLS + c]; }
    double scale(Instrument k, int c) const { return scale_[k * CONTROLS + c]; }
    Times timeline(Instrument k) const {
        const double *m = &center_[k * CONTROLS], *s = &scale_[k * CONTROLS];
        return { { m[0], m[1], m[2] }, { s[0], s[1], s[2] } };
    }

private:
    struct Cue { std::string term, name; int kind; double amount; std::vector<std::pair<std::string, double>> links; };
    struct Direction { Vec timbre, dials, q; double distance = 0; bool family = false; };
    struct Mix { Dials z; VecF shift, offset; std::array<Vec, 3> color; };
    struct Parts { Vec z, r, c; std::array<Vec, 3> maps; };
    struct Role { const char* name = nullptr; };

    std::vector<Cue> parse(int book, const std::string& text, std::vector<std::string>* rest) const;
    int profile(int k, const std::string& label) const;
    Direction direction(int k, const std::vector<Cue>& cues, Plan& info, std::vector<Cue>& used, std::vector<std::string>& extra) const;
    Direction bounded(int k, Vec q, double radius) const;
    Mix combine(int k, const Direction& d, const Dials& base, double patch, const Dials& locked) const;
    Mix anchored(int k, const Direction& d, const std::vector<Cue>& used, const Dials& base, double patch, const Dials& locked, Plan& info) const;
    Vec moves(int k, const Dials& base, const Direction& d) const;
    Dials suggest(const Dials& z, const Vec& offset, int k, double strength, const Dials& locked) const;
    void order_times(Dials& z, const Dials& fixed, int k, double lower, double upper) const;

    VecF encode(const std::string& line) const;
    bool embed(const std::string& text, VecF& out) const;
    bool project(int k, const std::string& text, Vec& out) const;
    Parts separate(int k, const Vec& values) const;

    const std::vector<Dials>& propose(Instrument k, const char* role, const std::vector<uint64_t>& seeds, double hz);
    Dials initial(const Request& r);
    void start(const Request& r, const std::vector<Cue>& used, const Dials& base, double patch, const Dials& locked, Dials& z, Plan& info);

    Nets& nets_;
    Vec center_, scale_; // by instrument, then control
    std::map<std::string, int> profiles_, words_, tokens_;
    std::vector<std::map<std::string, int>> books_;
    struct Draw { std::string key; std::vector<Dials> rows; };
    std::list<Draw> proposals_;
};

} // namespace drumform
