#include "Kit.h"
#include "signal.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>

#if defined(_WIN32) && defined(DRUMFORM_PLUGIN_VULKAN)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

bool PadRequest::operator==(const PadRequest& o) const {
  const auto &a = settings, &b = o.settings;
  return prompt == o.prompt && a.instrument == b.instrument && a.seed == b.seed && a.style_seed == b.style_seed && a.amount == b.amount &&
         a.suggest == b.suggest && a.width == b.width && a.hz == b.hz && a.semitones == b.semitones && a.keep_envelope == b.keep_envelope &&
         a.detail == b.detail && a.tail == b.tail && a.dips == b.dips && a.held == b.held && a.frozen == b.frozen && a.pinned == b.pinned &&
         std::equal(a.knobs, a.knobs + DRUMFORM_CONTROLS, b.knobs) && std::equal(a.timing, a.timing + 3, b.timing) &&
         std::equal(a.tone, a.tone + 4, b.tone);
}

std::unique_lock<std::recursive_timed_mutex> graphicsTurn() {
  static std::recursive_timed_mutex mutex;
  return std::unique_lock<std::recursive_timed_mutex>(mutex, std::chrono::seconds(5));
}

struct Kit::Engine {
  drumform_engine* engine = nullptr;
  std::mutex mutex; // the engine takes one caller at a time
  ~Engine() { drumform_close(engine); }
};

std::shared_ptr<Kit::Engine> Kit::open(const std::string& model, const std::string& device, std::string& error) {
  static std::mutex mutex;
  static std::map<std::string, std::weak_ptr<Engine>> engines;
  std::lock_guard<std::mutex> lock(mutex);
  auto& entry = engines[device + "|" + model];
  if (auto engine = entry.lock()) return engine;
#if defined(_WIN32) && defined(DRUMFORM_PLUGIN_VULKAN)
  {
    const auto turn = graphicsTurn();
    // Loaded on first use, so the plug-in itself opens on a computer without Vulkan.
    if (!LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
      error = "Drumform needs Vulkan. Update this computer's graphics driver.";
      return nullptr;
    }
    ggml_backend_dev_count(); // starts Vulkan, once per process
  }
#endif
  char text[512] = "";
  auto* opened = drumform_open(model.c_str(), device.c_str(), 0, text, sizeof(text));
  if (!opened) {
    error = text;
    return nullptr;
  }
  auto engine = std::make_shared<Engine>();
  engine->engine = opened;
  entry = engine;
  return engine;
}

Kit::~Kit() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    quit_ = true;
  }
  wake_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void Kit::configure(std::string model, std::string device) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (configured_ && model == model_ && device == device_ && state_ != State::failed) return;
  model_ = std::move(model);
  device_ = std::move(device);
  configured_++;
  state_ = State::idle;
  for (auto& slot : slots_) if (!slot.error.empty()) slot.revision++;
  wake_.notify_all();
}

void Kit::setRate(double rate) {
  std::lock_guard<std::mutex> lock(mutex_);
  rate_ = rate;
  wake_.notify_all();
}

void Kit::set(int pad, const PadRequest& request) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = slots_[pad];
  if (slot.set && slot.wanted == request) return;
  slot.wanted = request;
  slot.set = true;
  slot.revision++;
  wake_.notify_all();
}

void Kit::activate() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!worker_.joinable()) worker_ = std::thread(&Kit::run, this);
}

std::string Kit::message() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return message_;
}
bool Kit::busy(int pad) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return slots_[pad].revision != slots_[pad].done;
}
bool Kit::busy() const {
  if (state_ == State::failed) return false;
  std::lock_guard<std::mutex> lock(mutex_);
  return worker_.joinable() && !model_.empty() && next() >= 0;
}
HitPtr Kit::hit(int pad) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return slots_[pad].hit;
}
std::string Kit::error(int pad) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return slots_[pad].error;
}

int Kit::next() const {
  for (int i = 0; i < PADS; i++) {
    const int pad = (selected_ + i) % PADS;
    if (slots_[pad].revision != slots_[pad].done) return pad;
  }
  return -1;
}

void Kit::run() {
  std::shared_ptr<Engine> engine;
  uint64_t configured = 0;
  double rate = 0;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    wake_.wait(lock, [&] {
      return quit_ || rate_ != rate || (configured_ != configured && !model_.empty()) || (engine && configured_ == configured && next() >= 0);
    });
    if (quit_) return;
    if (rate_ != rate) { // the same hits for another sample rate
      rate = rate_;
      std::array<HitPtr, PADS> hits;
      for (int i = 0; i < PADS; i++) hits[i] = slots_[i].hit;
      lock.unlock();
      for (int i = 0; i < PADS; i++) if (hits[i]) publish(i, hits[i], rate);
      lock.lock();
      continue;
    }
    if (configured_ != configured) {
      configured = configured_;
      const auto model = model_, device = device_;
      state_ = State::loading;
      lock.unlock();
      engine.reset();
      std::string error;
      engine = open(model, device, error);
      lock.lock();
      if (configured_ != configured) continue;
      message_ = engine ? drumform_backend(engine->engine) : error;
      state_ = engine ? State::ready : State::failed;
      continue;
    }
    const int pad = next();
    PadRequest request = slots_[pad].wanted;
    const uint64_t revision = slots_[pad].revision;
    lock.unlock();

    // A change during a slow render replaces it. A quick one finishes, so a dragged knob is heard.
    struct Watch { Kit* kit; int pad; uint64_t revision, configured; std::chrono::steady_clock::time_point start; } watch{
        this, pad, revision, configured, std::chrono::steady_clock::now()};
    const auto cancel = [](void* user) -> int {
      const auto& w = *static_cast<Watch*>(user);
      std::lock_guard<std::mutex> guard(w.kit->mutex_);
      return w.kit->quit_ || w.kit->configured_ != w.configured ||
             (w.kit->slots_[w.pad].revision != w.revision && std::chrono::steady_clock::now() - w.start > std::chrono::milliseconds(1500));
    };
    char error[512] = "";
    request.settings.prompt = request.prompt.c_str();
    HitPtr hit;
    {
      std::lock_guard<std::mutex> turn(engine->mutex);
      hit = HitPtr(drumform_render(engine->engine, &request.settings, cancel, &watch, error, sizeof(error)),
                   [](const drumform_hit* h) { drumform_hit_free(const_cast<drumform_hit*>(h)); });
    }
    if (hit && rate > 0) publish(pad, hit, rate);
    lock.lock();
    auto& slot = slots_[pad];
    if (hit) {
      slot.hit = hit;
      slot.error.clear();
      slot.done = revision;
    } else if (slot.revision == revision && configured_ == configured && !quit_) {
      slot.error = error; // the last good hit keeps playing
      slot.done = revision;
    }
  }
}

void Kit::publish(int pad, const HitPtr& hit, double rate) {
  auto sample = std::make_shared<PadSample>();
  sample->rate = rate;
  // The preroll is silent until just before the strike. Skipping it makes the pad answer sooner.
  constexpr int start = DRUMFORM_PREROLL - 72;
  for (int channel = 0; channel < 2; channel++) {
    drumform::Vec audio;
    for (int i = start; i < hit->frames; i++) audio.push_back(hit->audio[i * hit->channels + std::min(channel, hit->channels - 1)]);
    if (rate != DRUMFORM_RATE) audio = drumform::resample(audio, DRUMFORM_RATE / rate);
    const size_t fade = std::min<size_t>(audio.size(), 24);
    for (size_t i = 0; i < fade; i++) audio[i] *= static_cast<double>(i) / fade;
    sample->audio[channel].assign(audio.begin(), audio.end());
  }
  std::lock_guard<std::mutex> lock(sampleMutex_);
  samples_[pad] = sample;
  kept_.push_back(sample);
  // Two references are this list's and, for current samples, the array's.
  kept_.erase(std::remove_if(kept_.begin(), kept_.end(), [](const SamplePtr& s) { return s.use_count() == 1; }), kept_.end());
  published_++;
}

void Kit::collect(std::array<SamplePtr, PADS>& current) {
  if (published_.load() == collected_ || !sampleMutex_.try_lock()) return;
  current = samples_;
  collected_ = published_.load();
  sampleMutex_.unlock();
}

std::string saveHit(const std::string& folder, const PadRequest& request, const drumform_hit& hit) {
  namespace fs = std::filesystem;
  std::string name = drumform_instrument_name(request.settings.instrument);
  std::string words;
  for (const char c : request.prompt) { // names stay plain ASCII
    if (std::isalnum(static_cast<unsigned char>(c)) && static_cast<unsigned char>(c) < 128) words += c;
    else if (!words.empty() && words.back() != ' ') words += ' ';
    if (words.size() >= 48) break;
  }
  while (!words.empty() && words.back() == ' ') words.pop_back();
  if (!words.empty()) name += " - " + words;
  name += " - " + std::to_string(request.settings.seed);
  const auto directory = fs::u8path(folder);
  fs::create_directories(directory);
  auto path = directory / (name + ".wav");
  for (int i = 2; fs::exists(path); i++) path = directory / (name + " (" + std::to_string(i) + ").wav");
  const auto text = path.u8string();
  const std::string result(text.begin(), text.end());
  char error[512] = "";
  if (drumform_write_wav(result.c_str(), &hit, error, sizeof(error))) throw std::runtime_error(error);
  return result;
}
