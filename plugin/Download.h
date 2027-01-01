// Download.h: gets the model from Hugging Face with the system's curl, on a thread of its own. Nothing here depends on iPlug2.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>

// The file grows as "<name>.part" and gets its real name once its size and SHA-256 are right, so what
// findModel sees is always whole. Stopping keeps the part, and the next download carries on from there.
// Only one download writes to a folder at a time, in any process. Others wait for it, and take over if it stops.
class Download {
public:
  static constexpr const char* name = "drumform-v1-f16.gguf";
  static constexpr int64_t size = 318244640;

  ~Download();
  void start(const std::filesystem::path& folder);
  void stop() { stop_ = true; }
  bool running() const { return running_; }
  bool failed() const { return failed_; }
  float progress() const { return progress_; }
  std::string message() const; // what it is doing, or how it ended. Empty before the first start.

private:
  void run(const std::filesystem::path& folder);
  void tell(const std::string& message);
  void fail(const std::string& message);
  bool pause(int milliseconds) const; // false when it should stop

  std::thread worker_;
  std::atomic<bool> running_{false}, stop_{false}, failed_{false};
  std::atomic<float> progress_{0};
  mutable std::mutex mutex_;
  std::string message_;
};
