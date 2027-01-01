#include "Kit.h"
#include "signal.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <map>

#if defined(_WIN32) && defined(DRUMFORM_PLUGIN_VULKAN)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

bool PadRequest::sameSound(const PadRequest& o) const {
  const auto &a = settings, &b = o.settings;
  if (a.frozen && !std::equal(a.base, a.base + DRUMFORM_CONTROLS, b.base)) return false;
  if (a.pinned && !(std::equal(a.pin_times, a.pin_times + 3, b.pin_times) && std::equal(a.pin_levels, a.pin_levels + 4, b.pin_levels))) return false;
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
  const bool settled = slot.set && slot.revision == slot.done && slot.error.empty();
  const bool restart = slot.wanted.reload != request.reload || slot.wanted.variation != request.variation;
  slot.wanted = request;
  slot.set = true;
  slot.stuck = false;
  if (const auto take = settled ? find(pad, request) : nullptr) { // it is here already, so nothing to render
    slot.hit = take->hit;
    slot.request = take->request;
    if (restart) {
      slot.anchor = take->hit;
      std::lock_guard<std::mutex> guard(sampleMutex_);
      samples_[pad] = {take};
      published_++;
    }
  } else slot.revision++;
  wake_.notify_all();
}

void Kit::select(int pad, bool alone) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (pad == selected_ && alone == alone_) return;
  selected_ = pad;
  alone_ = alone;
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
  return slots_[pad].revision != slots_[pad].done && (!alone_ || pad == selected_);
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
  for (int i = 0; i < (alone_ ? 1 : PADS); i++) {
    const int pad = (selected_ + i) % PADS;
    if (slots_[pad].revision != slots_[pad].done) return pad;
  }
  return -1;
}

int Kit::fresh(int pad) const {
  std::lock_guard<std::mutex> lock(sampleMutex_);
  return static_cast<int>(std::count_if(samples_[pad].begin(), samples_[pad].end(), [](const SamplePtr& s) { return s && !s->struck; }));
}
bool Kit::refilling() const {
  if (state_ != State::ready) return false;
  std::lock_guard<std::mutex> lock(mutex_);
  for (int pad = 0; pad < PADS; pad++) {
    const auto& slot = slots_[pad];
    if (slot.wanted.reload && (!alone_ || pad == selected_) && !slot.stuck && slot.error.empty() && fresh(pad) < 2) return true;
  }
  return false;
}
SamplePtr Kit::find(int pad, const PadRequest& request) const {
  std::lock_guard<std::mutex> lock(sampleMutex_);
  for (const auto& sample : samples_[pad]) if (sample && sample->request.sameSound(request)) return sample;
  return nullptr;
}
SamplePtr Kit::heard(int pad) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto& slot = slots_[pad];
  if (!slot.wanted.reload || slot.revision != slot.done) return nullptr;
  std::lock_guard<std::mutex> guard(sampleMutex_);
  SamplePtr last;
  for (const auto& sample : samples_[pad]) if (sample && sample->struck > (last ? last->struck.load() : 0)) last = sample;
  return last;
}

static std::shared_ptr<PadSample> convert(const HitPtr& hit, const PadRequest& request, double rate) {
  auto sample = std::make_shared<PadSample>();
  sample->rate = rate;
  sample->request = request;
  sample->request.settings.prompt = nullptr;
  sample->hit = hit;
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
  return sample;
}

// Where a pad's next take goes: a free place, or the take heard longest ago. Never one that is still
// fresh, and never the last one heard, because the window shows it.
static int place(const std::array<SamplePtr, TAKES>& takes) {
  int oldest = -1;
  uint64_t last = 0;
  for (int i = 0; i < TAKES; i++) {
    if (!takes[i]) return i;
    const uint64_t struck = takes[i]->struck;
    last = std::max(last, struck);
    if (struck && (oldest < 0 || struck < takes[oldest]->struck)) oldest = i;
  }
  return oldest >= 0 && takes[oldest]->struck < last ? oldest : -1;
}

int Kit::nextTake() const {
  int best = -1, fewest = 0;
  for (int pad = 0; pad < PADS; pad++) {
    const auto& slot = slots_[pad];
    if (!slot.wanted.reload || (alone_ && pad != selected_) || slot.stuck || !slot.anchor || !slot.error.empty() || slot.revision != slot.done) continue;
    {
      std::lock_guard<std::mutex> guard(sampleMutex_);
      if (place(samples_[pad]) < 0) continue;
    }
    const int ready = fresh(pad);
    if (best < 0 || ready < fewest || (ready == fewest && slot.refilled < slots_[best].refilled)) best = pad, fewest = ready;
  }
  return best;
}

PadRequest Kit::vary(const Slot& slot, bool sameTiming) {
  PadRequest request = slot.wanted;
  auto& r = request.settings;
  r.seed = std::uniform_int_distribution<uint32_t>(0, 9999999)(random_);
  r.frozen = request.variation < .995;
  std::fill_n(r.base, DRUMFORM_CONTROLS, 0.f);
  if (!r.frozen) return request;
  std::normal_distribution<double> normal; // the controls are in standard deviations
  for (int i = 0; i < DRUMFORM_CONTROLS; i++) {
    const double stray = sameTiming && i <= DRUMFORM_DECAY ? 0 : request.variation * normal(random_);
    r.base[i] = i == DRUMFORM_WIDTH ? 0.f : static_cast<float>(std::clamp(slot.anchor->controls[i] + stray, -3., 3.));
  }
  return request;
}

void Kit::run() {
  std::shared_ptr<Engine> engine;
  uint64_t configured = 0;
  double rate = 0;
  std::unique_lock<std::mutex> lock(mutex_);
  const auto work = [&] {
    return quit_ || rate_ != rate || (configured_ != configured && !model_.empty()) ||
           (engine && configured_ == configured && (next() >= 0 || (rate > 0 && nextTake() >= 0)));
  };
  for (;;) {
    while (!work()) { // the audio thread does not wake anyone, so look for played takes while a pad reloads
      if (std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.wanted.reload; })) wake_.wait_for(lock, std::chrono::milliseconds(4));
      else wake_.wait(lock);
    }
    if (quit_) return;
    if (rate_ != rate) { // the same hits for another sample rate
      rate = rate_;
      std::array<std::pair<HitPtr, PadRequest>, PADS> hits;
      for (int i = 0; i < PADS; i++) hits[i] = {slots_[i].hit, slots_[i].request};
      lock.unlock();
      for (int i = 0; i < PADS; i++) if (hits[i].first) publish(i, convert(hits[i].first, hits[i].second, rate), true);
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
    const bool extra = next() < 0; // another take for a pad that reloads
    const int pad = extra ? nextTake() : next();
    if (pad < 0) continue;
    const PadRequest wanted = slots_[pad].wanted;
    PadRequest request = extra ? vary(slots_[pad], false) : wanted;
    const PadRequest steady = extra ? vary(slots_[pad], true) : wanted;
    const uint64_t revision = slots_[pad].revision;
    lock.unlock();

    // A change during a slow render replaces it. A quick one finishes, so a dragged knob is heard.
    // An extra take makes way for any change.
    struct Watch { Kit* kit; int pad; uint64_t revision, configured; bool extra; std::chrono::steady_clock::time_point start; } watch{
        this, pad, revision, configured, extra, std::chrono::steady_clock::now()};
    const auto cancel = [](void* user) -> int {
      const auto& w = *static_cast<Watch*>(user);
      std::lock_guard<std::mutex> guard(w.kit->mutex_);
      if (w.extra && (w.kit->next() >= 0 || !w.kit->slots_[w.pad].wanted.reload)) return 1;
      return w.kit->quit_ || w.kit->configured_ != w.configured ||
             (w.kit->slots_[w.pad].revision != w.revision && std::chrono::steady_clock::now() - w.start > std::chrono::milliseconds(1500));
    };
    char error[512] = "";
    HitPtr hit;
    for (int attempt = 0; attempt < (extra ? 2 : 1) && !hit; attempt++) {
      if (attempt) request = steady; // three stray times can be impossible together
      auto settings = request.settings;
      settings.prompt = request.prompt.c_str();
      std::lock_guard<std::mutex> turn(engine->mutex);
      hit = HitPtr(drumform_render(engine->engine, &settings, cancel, &watch, error, sizeof(error)),
                   [](const drumform_hit* h) { drumform_hit_free(const_cast<drumform_hit*>(h)); });
      if (!hit && cancel(&watch)) break;
    }
    const auto sample = hit && rate > 0 ? convert(hit, request, rate) : nullptr;
    if (!extra && sample) publish(pad, sample, true);
    lock.lock();
    auto& slot = slots_[pad];
    if (extra) {
      const bool current = slot.wanted.reload && slot.wanted.variation == wanted.variation && slot.revision == revision && configured_ == configured;
      if (current && sample) {
        publish(pad, sample, false);
        slot.refilled = sample->serial;
      } else if (current) slot.stuck = next() < 0 && !quit_;
    } else if (hit) {
      slot.hit = slot.anchor = hit;
      slot.request = request;
      slot.error.clear();
      slot.done = revision;
    } else if (slot.revision == revision && configured_ == configured && !quit_) {
      slot.error = error; // the last good hit keeps playing
      slot.done = revision;
    }
  }
}

void Kit::publish(int pad, const std::shared_ptr<PadSample>& sample, bool alone) {
  std::lock_guard<std::mutex> lock(sampleMutex_);
  sample->serial = ++serial_;
  const int index = alone ? 0 : place(samples_[pad]);
  if (index < 0) return;
  if (alone) samples_[pad] = {};
  samples_[pad][index] = sample;
  kept_.push_back(sample);
  // Two references are this list's and, for current samples, the array's.
  kept_.erase(std::remove_if(kept_.begin(), kept_.end(), [](const SamplePtr& s) { return s.use_count() == 1; }), kept_.end());
  published_++;
}

void Kit::collect(Takes& current) {
  if (published_.load() == collected_ || !sampleMutex_.try_lock()) return;
  current = samples_;
  collected_ = published_.load();
  sampleMutex_.unlock();
}

SamplePtr Kit::strike(const Takes& takes, int pad) {
  const PadSample* best = nullptr;
  const SamplePtr* found = nullptr;
  for (const auto& take : takes[pad])
    if (take && (!best || std::make_pair(take->struck.load(), take->serial) < std::make_pair(best->struck.load(), best->serial))) best = take.get(), found = &take;
  if (!found) return nullptr;
  best->struck = ++strikes_;
  return *found;
}
