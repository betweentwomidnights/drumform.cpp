#include "Download.h"
#include "Platform.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#define environ (*_NSGetEnviron()) // a plug-in cannot use the variable itself
#else
extern char** environ;
#endif
#endif

namespace fs = std::filesystem;

namespace {
constexpr const char* source = "https://huggingface.co/thepatch/drumform-v1-GGUF/resolve/main/";
constexpr const char* checksum = "ddf2f2ddecc6408287614340207461eea67f7d27ff23c495751c82670ed2bb46";

int64_t sizeOf(const fs::path& path) {
  std::error_code error;
  const auto size = fs::file_size(path, error);
  return error ? 0 : static_cast<int64_t>(size);
}
bool isFile(const fs::path& path) {
  std::error_code error;
  return fs::is_regular_file(path, error);
}
std::string megabytes(int64_t bytes) { return std::to_string(bytes / 1000000); }

class Sha256 {
public:
  void add(const unsigned char* data, size_t count) {
    for (size_t i = 0; i < count; i++) {
      block_[length_++ % 64] = data[i];
      if (length_ % 64 == 0) mix();
    }
  }
  std::string hex() {
    const uint64_t bits = length_ * 8;
    const unsigned char end = 0x80, zero = 0;
    add(&end, 1);
    while (length_ % 64 != 56) add(&zero, 1);
    for (int shift = 56; shift >= 0; shift -= 8) {
      const auto byte = static_cast<unsigned char>(bits >> shift);
      add(&byte, 1);
    }
    std::string text;
    for (const uint32_t word : state_)
      for (int shift = 28; shift >= 0; shift -= 4) text += "0123456789abcdef"[word >> shift & 15];
    return text;
  }

private:
  static uint32_t turn(uint32_t x, int bits) { return x >> bits | x << (32 - bits); }
  void mix() {
    static constexpr uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
      0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
      0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
      0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
      0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
      0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
      w[i] = uint32_t(block_[i * 4]) << 24 | uint32_t(block_[i * 4 + 1]) << 16 | uint32_t(block_[i * 4 + 2]) << 8 | block_[i * 4 + 3];
    for (int i = 16; i < 64; i++)
      w[i] = w[i - 16] + w[i - 7] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ w[i - 15] >> 3) + (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ w[i - 2] >> 10);
    auto [a, b, c, d, e, f, g, h] = state_;
    for (int i = 0; i < 64; i++) {
      const uint32_t x = h + (turn(e, 6) ^ turn(e, 11) ^ turn(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t y = (turn(a, 2) ^ turn(a, 13) ^ turn(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g, g = f, f = e, e = d + x, d = c, c = b, b = a, a = x + y;
    }
    const uint32_t mixed[8] = {a, b, c, d, e, f, g, h};
    for (int i = 0; i < 8; i++) state_[i] += mixed[i];
  }

  std::array<uint32_t, 8> state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  unsigned char block_[64]{};
  uint64_t length_ = 0;
};

// Held by the one download that may write to a folder. The system lets go of it when a process ends.
class Lock {
public:
  enum class Result { taken, busy, refused };
  Lock() = default;
  Lock(const Lock&) = delete;
#if defined(_WIN32)
  ~Lock() { if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_); }
  Result take(const fs::path& folder) {
    handle_ = CreateFileW((folder / (std::string(Download::name) + ".lock")).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                          FILE_ATTRIBUTE_HIDDEN | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (handle_ != INVALID_HANDLE_VALUE) return Result::taken;
    return GetLastError() == ERROR_SHARING_VIOLATION ? Result::busy : Result::refused;
  }

private:
  HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
  ~Lock() { if (handle_ >= 0) close(handle_); }
  Result take(const fs::path& folder) { // the folder itself, which leaves no file behind
    if (handle_ < 0) handle_ = open(folder.c_str(), O_RDONLY | O_CLOEXEC);
    if (handle_ < 0) return Result::refused;
    if (!flock(handle_, LOCK_EX | LOCK_NB)) return Result::taken;
    return errno == EWOULDBLOCK || errno == EINTR ? Result::busy : Result::refused;
  }
  int handle() const { return handle_; }

private:
  int handle_ = -1;
#endif
};

// One run of curl, which adds to the part. It ends with this object, and with this process.
class Curl {
public:
  Curl(const Curl&) = delete;
#if defined(_WIN32)
  Curl(const fs::path& part, const Lock&) {
    wchar_t system[MAX_PATH] = L"";
    GetSystemDirectoryW(system, MAX_PATH);
    const std::wstring program = std::wstring(system) + L"\\curl.exe";
    std::wstring command = L"curl.exe";
    // A bare file name, as not every curl.exe can take a path outside the system's code page.
    for (const auto& argument : arguments(plug::utf8(part.filename()))) command += L" " + std::wstring(argument.begin(), argument.end());
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION info{};
    if (!CreateProcessW(program.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr,
                        part.parent_path().c_str(), &startup, &info)) return;
    process_ = info.hProcess;
    job_ = CreateJobObjectW(nullptr, nullptr); // so that curl does not outlive a host that crashes
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    AssignProcessToJobObject(job_, process_);
    ResumeThread(info.hThread);
    CloseHandle(info.hThread);
  }
  ~Curl() {
    if (!process_) return;
    TerminateProcess(process_, 1);
    WaitForSingleObject(process_, 5000); // it may still hold the part
    CloseHandle(process_);
    if (job_) CloseHandle(job_);
  }
  bool started() const { return process_; }
  bool running() {
    if (WaitForSingleObject(process_, 0) == WAIT_TIMEOUT) return true;
    DWORD code = 1;
    GetExitCodeProcess(process_, &code);
    code_ = static_cast<int>(code);
    return false;
  }

private:
  HANDLE process_ = nullptr, job_ = nullptr;
#else
  Curl(const fs::path& part, const Lock& lock) {
    auto words = arguments(part.string());
    words.insert(words.begin(), "curl");
    std::vector<char*> command;
    for (auto& word : words) command.push_back(word.data());
    command.push_back(nullptr);
    // Its unused input keeps the lock, so if the host crashes no other download starts until curl is done too.
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, lock.handle(), STDIN_FILENO);
    if (posix_spawn(&process_, "/usr/bin/curl", &actions, nullptr, command.data(), environ)) process_ = -1;
    posix_spawn_file_actions_destroy(&actions);
  }
  ~Curl() {
    if (process_ <= 0) return;
    kill(process_, SIGKILL);
    while (waitpid(process_, nullptr, 0) < 0 && errno == EINTR) {}
  }
  bool started() const { return process_ > 0 || ended_; }
  bool running() {
    if (ended_) return false;
    int status = 0;
    const pid_t result = waitpid(process_, &status, WNOHANG);
    if (!result || (result < 0 && errno == EINTR)) return true;
    code_ = result > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    ended_ = true;
    process_ = -1;
    return false;
  }

private:
  pid_t process_ = -1;
  bool ended_ = false;
#endif
public:
  int code() const { return code_; }

private:
  static std::vector<std::string> arguments(const std::string& output) {
    return {"-q", "-sfL", "--proto", "=https", "--connect-timeout", "20", "--speed-limit", "1", "--speed-time", "30", // gives up when nothing arrives
            "-C", "-", "-o", output, std::string(source) + Download::name};
  }
  int code_ = -1;
};

std::string reason(int code) {
  switch (code) {
    case 5: case 6: case 7: case 28: case 35: case 60: return "could not reach hugging face. check your connection and try again.";
    case 22: case 33: return "hugging face did not send the model. try again later, or download it in a browser.";
    case 23: return "could not write the model. is the disk full?";
    default: return "the download broke off (curl " + std::to_string(code) + "). try again to carry on.";
  }
}
} // namespace

Download::~Download() {
  stop();
  if (worker_.joinable()) worker_.join();
}

void Download::start(const fs::path& folder) {
  if (running_) return;
  if (worker_.joinable()) worker_.join();
  stop_ = failed_ = false;
  progress_ = 0;
  tell("starting the download...");
  running_ = true;
  try {
    worker_ = std::thread([this, folder] {
      try {
        run(folder);
      } catch (const std::exception& error) {
        fail(error.what());
      }
      running_ = false;
    });
  } catch (...) {
    running_ = false;
    throw;
  }
}

std::string Download::message() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return message_;
}
void Download::tell(const std::string& message) {
  std::lock_guard<std::mutex> lock(mutex_);
  message_ = message;
}
void Download::fail(const std::string& message) {
  tell(message);
  failed_ = true;
}
bool Download::pause(int milliseconds) const {
  for (; milliseconds > 0 && !stop_; milliseconds -= 50) std::this_thread::sleep_for(std::chrono::milliseconds(50));
  return !stop_;
}

void Download::run(const fs::path& folder) {
  const fs::path file = folder / name, part = folder / (std::string(name) + ".part");
  const auto follow = [&](const char* doing) {
    const auto bytes = std::min(sizeOf(part), size);
    progress_ = static_cast<float>(bytes) / size;
    tell(doing + megabytes(bytes) + " of " + megabytes(size) + " MB");
  };
  const auto stopped = [&] {
    const auto bytes = sizeOf(part);
    tell(bytes ? "stopped at " + megabytes(bytes) + " MB. download again to carry on." : "");
  };
  std::error_code error;
  fs::create_directories(folder, error);

  Lock lock;
  int refused = 0; // a lock that another download just let go of can take a moment to clear
  for (auto result = lock.take(folder); result != Lock::Result::taken; result = lock.take(folder)) {
    if (result == Lock::Result::refused && ++refused > 20) return fail("could not write to " + plug::utf8(folder));
    if (result == Lock::Result::busy) follow("another window is downloading the model: ");
    if (!pause(100)) return tell("");
    if (isFile(file)) break;
  }

  for (int tries = 0; !isFile(file) && sizeOf(part) != size;) {
    const auto before = sizeOf(part);
    if (before > size) fs::remove(part, error);
    int code = 0;
    {
      Curl curl(part, lock);
      if (!curl.started()) return fail("could not start curl. download the model in a browser instead.");
      while (curl.running()) {
        follow("downloading the model: ");
        if (!pause(100)) break;
      }
      code = curl.code();
    }
    if (stop_) return stopped();
    const auto now = sizeOf(part);
    if (now == size) break;
    if (!code) {
      fs::remove(part, error);
      return fail("the model on hugging face has changed. look for a newer drumform.");
    }
    tries = now > before ? 1 : tries + 1; // a connection that drops now and then still gets there
    if (tries == 3) return fail(reason(code));
    follow("waiting for the connection: ");
    if (!pause(2000)) return stopped();
  }

  if (!isFile(file)) {
    progress_ = 1;
    tell("checking the download...");
    Sha256 sum;
    {
      std::ifstream input(part, std::ios::binary);
      std::vector<char> block(1 << 20);
      while (input.read(block.data(), block.size()), input.gcount()) {
        if (stop_) return stopped();
        sum.add(reinterpret_cast<const unsigned char*>(block.data()), static_cast<size_t>(input.gcount()));
      }
    }
    if (sum.hex() != checksum) {
      fs::remove(part, error);
      return fail("the download was damaged, so it was deleted. try again.");
    }
    fs::rename(part, file, error);
    for (int i = 0; i < 20 && error && pause(200); i++) fs::rename(part, file, error); // a virus scanner can hold a new file for a moment
    if (error) return fail("could not rename the download: " + error.message());
  }
  progress_ = 1;
  tell("loading drumform...");
}
