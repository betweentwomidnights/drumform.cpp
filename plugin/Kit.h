// Kit.h: six pads that one worker thread keeps rendered. Nothing here depends on iPlug2.
#pragma once

#include "drumform.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

constexpr int PADS = DRUMFORM_INSTRUMENTS;
constexpr int TAKES = 8; // kept per pad while it reloads

// What a pad should sound like.
struct PadRequest {
  drumform_request settings{}; // its prompt pointer is unused
  std::string prompt;
  // While a pad reloads, the worker keeps more takes of it ready and every strike plays another one.
  // Variation is how far they stray: at 0 the controls stay put and only the texture changes, and at
  // 1 each take is as new as a new seed.
  bool reload = false;
  double variation = 1;
  bool sameSound(const PadRequest& other) const; // apart from reload and variation
  bool operator==(const PadRequest& other) const {
    return reload == other.reload && variation == other.variation && sameSound(other);
  }
};
using HitPtr = std::shared_ptr<const drumform_hit>;

// A hit at the host's sample rate, ready for the audio thread.
struct PadSample {
  std::array<std::vector<float>, 2> audio;
  double rate = 0;
  PadRequest request;
  HitPtr hit;
  uint64_t serial = 0;
  mutable std::atomic<uint64_t> struck{0}; // counts up with every strike, 0 for a take nobody heard yet
};
using SamplePtr = std::shared_ptr<const PadSample>;
using Takes = std::array<std::array<SamplePtr, TAKES>, PADS>;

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
  // The selected pad renders first. With `alone`, the others wait until that changes.
  void select(int pad, bool alone);
  // Starts the worker. Hosts scan plug-ins by creating them, and a scan should not load the model.
  void activate();

  State state() const { return state_; }
  std::string message() const; // the device, or why loading failed
  bool busy(int pad) const;
  bool busy() const;
  HitPtr hit(int pad) const;
  std::string error(int pad) const;
  int fresh(int pad) const;         // takes nobody heard yet
  SamplePtr heard(int pad) const;   // the last take a reloading pad played, or null
  bool refilling() const;           // a reloading pad is about to run out of fresh takes

  // Audio thread: picks up finished samples without waiting. The kit keeps a reference to each one
  // until the audio thread has let go, so memory is never freed there.
  void collect(Takes& current);
  // The take to play now: the oldest one nobody heard yet, or else the one heard longest ago.
  SamplePtr strike(const Takes& takes, int pad);

private:
  struct Slot {
    PadRequest wanted;
    uint64_t revision = 0, done = 0;
    bool set = false;
    bool stuck = false;    // a take failed, so wait for a change before trying again
    uint64_t refilled = 0; // the serial of its latest take
    PadRequest request;    // the one that made `hit`
    HitPtr hit, anchor;    // takes vary around the anchor
    std::string error;
  };
  struct Engine;
  static std::shared_ptr<Engine> open(const std::string& model, const std::string& device, std::string& error);
  void run();
  int next() const; // a pad that needs rendering, or -1. Needs the lock.
  int nextTake() const; // a reloading pad with room for a take, or -1. Needs the lock.
  PadRequest vary(const Slot& slot, bool sameTiming);
  SamplePtr find(int pad, const PadRequest& request) const;
  // Adds a take, or replaces them all.
  void publish(int pad, const std::shared_ptr<PadSample>& sample, bool alone);

  mutable std::mutex mutex_;
  std::condition_variable wake_;
  std::thread worker_;
  std::array<Slot, PADS> slots_;
  std::string model_, device_, message_;
  uint64_t configured_ = 0;
  double rate_ = 0;
  bool quit_ = false;
  std::atomic<State> state_{State::idle};
  int selected_ = 0;
  bool alone_ = false;

  mutable std::mutex sampleMutex_; // held only to copy pointers. Taken after mutex_.
  Takes samples_;
  uint64_t serial_ = 0;
  std::atomic<uint64_t> strikes_{0};
  std::mt19937 random_{std::random_device{}()}; // worker thread
  std::vector<SamplePtr> kept_;
  std::atomic<uint32_t> published_{0};
  uint32_t collected_ = 0; // audio thread
};
