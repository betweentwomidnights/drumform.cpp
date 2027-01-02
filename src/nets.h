// nets.h: the learned networks, as ggml graphs.
#pragma once

#include "common.h"

#include <functional>
#include <map>
#include <memory>

struct ggml_tensor;

namespace drumform {

// A GGUF file's contents that the host code reads directly.
struct HostArray {
    std::vector<int64_t> shape; // row-major, as NumPy had it
    VecF f;                     // one of these two, as the file had it
    Vec d;
    double operator[](size_t i) const { return f.empty() ? d[i] : f[i]; }
    size_t size() const { return f.size() + d.size(); }
};

// The GPU lacks an operation that a network needs.
struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Finds the GPUs, which starts their drivers. Once per process, and not needed for the CPU.
void find_gpus();

class Nets {
public:
    // device: "" or "gpu" for the largest GPU, "gpu:<index or name>", or "cpu". Only "" may end up on the CPU.
    Nets(const std::string& path, const std::string& device, int threads);
    ~Nets();
    Nets(const Nets&) = delete;

    const std::string& backend() const;
    const HostArray& array(const std::string& name) const; // scales., cond., stereo., potion., body.table and a few more
    const std::vector<std::string>& strings(const std::string& key) const;
    const std::string& digest() const;
    // After Unsupported: moves to the CPU when the device was left open. What array() returned is gone then.
    bool fall_back();

    // Called between solver steps; returning true stops with an exception.
    std::function<bool()> cancelled;

    // The 256 x 52 solver state after `steps` rotations. z: 12 controls, a style switch, 64 style values.
    VecF body(int instrument, VecF noise, const VecF& z, const VecF& offset, const VecF& shift, int steps = 32);
    VecF body_velocity(int instrument, const VecF& x, float t, const VecF& z, const VecF& offset, const VecF& shift);

    // Planar arrays: x is 2 x 15359, condition 33 x 15359. bridge picks the network.
    VecF filament(bool bridge, VecF x, const VecF& condition, int steps = 20);
    VecF needle(VecF x, const VecF& condition, int steps = 20);                  // 512 x 4, 512 x 52
    VecF lens(bool slow, const VecF& features, int frames, int bins, int label); // 10 maps in, 6 out
    // Five decay forecasts: noise and result 5 x 55 x 25, past 32 x 26 normalized cells.
    VecF tail(int instrument, VecF noise, const VecF& past, int draws, int steps = 24);
    VecF intent(int instrument, VecF noise, const VecF& inputs, int rows, int steps = 32); // rows x 12, 24 inputs
    VecF style(int instrument, VecF noise, const VecF& controls, int steps = 24);          // 64, 12

private:
    struct Impl;
    void load(const std::string& device);
    std::string path_;
    int threads_;
    bool open_; // the device was left open
    std::unique_ptr<Impl> d;
};

} // namespace drumform
