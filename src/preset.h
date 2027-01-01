// preset.h: Drumform's preset format, as JSON or in a WAV's DFRM chunk (drumform/presets.py).
#pragma once

#include "drumform.h"

#include <string>
#include <utility>
#include <vector>

namespace drumform {

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    double value = 0; // also 0 or 1 for a bool
    std::string text;
    std::vector<std::pair<std::string, Json>> items; // names are empty in an array
    const Json* find(const char* name) const;        // null when it is missing or null
};
Json parse_json(const std::string& text); // throws std::runtime_error

struct Preset {
    drumform_request request; // its prompt and adapter pointers are unused
    std::string prompt, model;
    std::string adapter; // the id of the fine-tune it needs, or empty
    Json json;
};
// Reads a preset JSON or a tagged WAV. Throws with a message for the user.
Preset read_preset(const std::string& path);

// drumform_write_wav with another preset text. Throws on failure.
void write_wav(const std::string& path, const drumform_hit& hit, const std::string& preset);

} // namespace drumform
