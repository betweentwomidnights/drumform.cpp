// Kit.h: six pads that one worker thread keeps rendered. Nothing here depends on iPlug2.
#pragma once

#include "drumform.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

constexpr int PADS = DRUMFORM_INSTRUMENTS;

// What a pad should sound like.
struct PadRequest {
  drumform_request settings{}; // its prompt pointer is unused
  std::string prompt;
  bool operator==(const PadRequest& other) const;
};

// A hit at the host's sample rate, ready for the audio thread.
struct PadSample {
  std::array<std::vector<float>, 2> audio;
  double rate = 0;
};
using SamplePtr = std::shared_ptr<const PadSample>;
using HitPtr = std::shared_ptr<const drumform_hit>;

// Held while the window starts OpenGL and while the engine finds the GPUs, so that they take turns.
// Intel's OpenGL and Vulkan drivers share IntelControlLib.dll, which crashes when one of them closes
// it as the other opens it. The wait has a limit: a stuck driver should not hang the host.
std::unique_lock<std::recursive_timed_mutex> graphicsTurn();

class Kit {
public:
  enum class State { idle, loading, ready, failed };

  ~Kit();
  // Model and device for this kit. Instances with the same choice share one engine.
  void configure(std::string model, std::string device);
  void setRate(double rate);
  void set(int pad, const PadRequest& request);
  void select(int pad) { selected_ = pad; } // rendered first
  // Starts the worker. Hosts scan plug-ins by creating them, and a scan should not load the model.
  void activate();

  State state() const { return state_; }
  std::string message() const; // the device, or why loading failed
  bool busy(int pad) const;
  bool busy() const;
  HitPtr hit(int pad) const;
  std::string error(int pad) const;

  // Audio thread: picks up finished samples without waiting. The kit keeps a reference to each one
  // until the audio thread has let go, so memory is never freed there.
  void collect(std::array<SamplePtr, PADS>& current);

private:
  struct Slot {
    PadRequest wanted;
    uint64_t revision = 0, done = 0;
    bool set = false;
    HitPtr hit;
    std::string error;
  };
  struct Engine;
  static std::shared_ptr<Engine> open(const std::string& model, const std::string& device, std::string& error);
  void run();
  int next() const; // a pad that needs rendering, or -1. Needs the lock.
  void publish(int pad, const HitPtr& hit, double rate);

  mutable std::mutex mutex_;
  std::condition_variable wake_;
  std::thread worker_;
  std::array<Slot, PADS> slots_;
  std::string model_, device_, message_;
  uint64_t configured_ = 0;
  double rate_ = 0;
  bool quit_ = false;
  std::atomic<State> state_{State::idle};
  std::atomic<int> selected_{0};

  std::mutex sampleMutex_; // held only to copy pointers
  std::array<SamplePtr, PADS> samples_;
  std::vector<SamplePtr> kept_;
  std::atomic<uint32_t> published_{0};
  uint32_t collected_ = 0; // audio thread
};

// Saves a hit as "<instrument> - <prompt> - <seed>.wav" in a folder, without replacing other files.
// Returns the UTF-8 path. Throws on failure.
std::string saveHit(const std::string& folder, const PadRequest& request, const drumform_hit& hit);
