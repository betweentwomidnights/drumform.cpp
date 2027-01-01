// adapter.h: Drumform's per-instrument fine-tunes (drumform/adapter.py).
#pragma once

#include "common.h"
#include "drumform.h"

// A safetensors file with two tensors: a shift of the instrument's embedding and a fixed timbre.
struct drumform_adapter {
    drumform::Instrument instrument;
    std::string base; // the manifest hash of the weights it was trained on
    std::string id;   // the file's SHA-256
    drumform::VecF delta, style; // 704 and 64
};

namespace drumform {

std::string sha256(const std::string& data); // in hex
drumform_adapter read_adapter(const std::string& path); // throws with a message for the user

} // namespace drumform
