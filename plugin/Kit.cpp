#include "Kit.h"
#include "dsp.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>

#if defined(_WIN32) && defined(DRUMFORM_PLUGIN_VULKAN)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

bool PadRequest::sameDrum(const PadRequest& o) const {
  const auto &a = settings, &b = o.settings;
  if (a.pinned && !(std::equal(a.pin_times, a.pin_times + 3, b.pin_times) && std::equal(a.pin_levels, a.pin_levels + 4, b.pin_levels))) return false;
  const auto id = [](const PadRequest& r) { return r.adapter ? drumform_adapter_id(r.adapter.get()) : ""; };
  if (std::strcmp(id(*this), id(o)) || missing != o.missing) return false;
  return prompt == o.prompt && a.instrument == b.instrument && a.style_seed == b.style_seed &&
         a.dips == b.dips && a.pinned == b.pinned;
}
bool PadRequest::sameSource(const PadRequest& o) const {
  const auto &a = settings, &b = o.settings;
  return a.seed == b.seed && a.frozen == b.frozen && (!a.frozen || std::equal(a.base, a.base + DRUMFORM_CONTROLS, b.base));
}
static bool sameSliders(const drumform_request& a, const drumform_request& b) {
  return a.amount == b.amount && a.suggest == b.suggest && a.width == b.width && a.hz == b.hz && a.detail == b.detail &&
         a.tail == b.tail && a.held == b.held && std::equal(a.knobs, a.knobs + DRUMFORM_CONTROLS, b.knobs);
}
bool PadRequest::sameSettings(const PadRequest& o) const { return variation == o.variation && sameSliders(settings, o.settings); }
bool PadRequest::sameFinish(const PadRequest& o) const {
  const auto &a = settings, &b = o.settings;
  return a.semitones == b.semitones && a.keep_envelope == b.keep_envelope && std::equal(a.timing, a.timing + 3, b.timing) && std::equal(a.tone, a.tone + 4, b.tone);
}
bool PadRequest::sameSound(const PadRequest& o) const { return sameDrum(o) && sameSource(o) && sameSliders(settings, o.settings) && sameFinish(o); }

static constexpr int MOVING = 3; // takes to keep while sliders move, so that none is far behind them

std::unique_lock<std::recursive_timed_mutex> graphicsTurn() {
  static std::recursive_timed_mutex mutex;
  return std::unique_lock<std::recursive_timed_mutex>(mutex, std::chrono::seconds(5));
}

// A request as the engine takes it. It points into `request`.
static drumform_request settingsOf(const PadRequest& request) {
  auto settings = request.settings;
  settings.prompt = request.prompt.c_str();
  settings.adapter = request.adapter.get();
  return settings;
}

static HitPtr wrap(const drumform_hit* hit) {
  return HitPtr(hit, [](const drumform_hit* h) { drumform_hit_free(const_cast<drumform_hit*>(h)); });
}

struct Kit::Engine {
  drumform_engine* engine = nullptr;
  std::mutex mutex; // the engine takes one caller at a time
  ~Engine() { drumform_close(engine); }
  // The device, which can change during a render. Kits share the engine, so ask here and not the engine.
  std::string name() const {
    std::lock_guard<std::mutex> lock(named_);
    return name_;
  }
  void rename() { // between renders
    std::lock_guard<std::mutex> lock(named_);
    name_ = drumform_backend(engine);
  }

private:
  mutable std::mutex named_;
  std::string name_;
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
  engine->rename();
  entry = engine;
  return engine;
}

Kit::~Kit() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    quit_ = true;
  }
  wake_.notify_all();
  if (worker_.joinable()) worker_.join(), polisher_.join();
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
  if (slot.set && (slot.wanted == request || adjust(pad, request))) return;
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
      slot.anchored = take->request;
      std::lock_guard<std::mutex> guard(sampleMutex_);
      take->stale = false;
      samples_[pad] = {take};
      published_++;
    }
  } else slot.revision++;
  wake_.notify_all();
}

// Automation can move a slider all the time. The takes that are ready stay until new ones at the new
// settings replace them, so there is always something fresh to play. When only the finish changes they
// are good to keep, and polish() edits them. A new prompt or seed is a sound to hear next: set() renders it.
bool Kit::adjust(int pad, const PadRequest& request) {
  auto& slot = slots_[pad];
  if (!slot.wanted.reload || !request.reload || !request.sameDrum(slot.wanted) || (!slot.error.empty() && !slot.stuck)) return false;
  std::lock_guard<std::mutex> guard(sampleMutex_);
  if (!request.sameSource(slot.wanted)) { // the window follows the takes it hears
    SamplePtr take;
    if (slot.followed && slot.followed->request.sameDrum(request) && slot.followed->request.sameSource(request)) take = slot.followed;
    for (const auto& sample : samples_[pad]) if (sample && sample->request.sameSource(request)) take = sample;
    if (!take || slot.revision != slot.done) return false;
    slot.hit = take->hit;
    slot.request = take->request;
  }
  if (request.variation != slot.wanted.variation && slot.hit) slot.anchor = slot.hit, slot.anchored = slot.request;
  if (!request.sameSettings(slot.wanted)) {
    for (const auto& sample : samples_[pad]) if (sample) sample->stale = !sample->request.sameSettings(request);
    if (slot.stuck) slot.stuck = false, slot.error.clear();
  }
  slot.wanted = request;
  wake_.notify_all();
  return true;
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
  if (worker_.joinable()) return;
  worker_ = std::thread(&Kit::run, this);
  polisher_ = std::thread(&Kit::polish, this);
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

bool Kit::times(int pad, drumform::Times& times) const {
  std::lock_guard<std::mutex> lock(mutex_);
  times = times_[pad];
  return times.scale[0] > 0;
}

double Kit::hz(int pad, double pitch) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return pitch_[pad][1] ? std::exp2(pitch_[pad][0] + pitch * pitch_[pad][1]) : 0;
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
  return static_cast<int>(std::count_if(samples_[pad].begin(), samples_[pad].end(), [](const SamplePtr& s) { return s && !*s->struck; }));
}
bool Kit::refilling() const {
  if (state_ != State::ready) return false;
  std::lock_guard<std::mutex> lock(mutex_);
  for (int pad = 0; pad < PADS; pad++) {
    const auto& slot = slots_[pad];
    if (!slot.wanted.reload || (alone_ && pad != selected_) || slot.stuck || !slot.error.empty()) continue;
    std::lock_guard<std::mutex> guard(sampleMutex_);
    if (std::count_if(samples_[pad].begin(), samples_[pad].end(), [&](const SamplePtr& s) {
          return s && !*s->struck && !s->stale && (s->rough || s->request.sameFinish(slot.wanted)); }) < 2) return true;
  }
  return false;
}
SamplePtr Kit::find(int pad, const PadRequest& request) const {
  std::lock_guard<std::mutex> lock(sampleMutex_);
  for (const auto& sample : samples_[pad]) if (sample && sample->request.sameSound(request)) return sample;
  return nullptr;
}
SamplePtr Kit::heard(int pad) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto& slot = slots_[pad];
  if (!slot.wanted.reload || slot.revision != slot.done) return nullptr;
  std::lock_guard<std::mutex> guard(sampleMutex_);
  SamplePtr last;
  for (const auto& sample : samples_[pad]) if (sample && *sample->struck > (last ? last->struck->load() : 0)) last = sample;
  if (last) slot.followed = last;
  return last;
}

using PadTakes = std::array<SamplePtr, TAKES>;

// Where a hit starts to sound, a little before the strike or after it. The gate looks near the strike only,
// so a loud tail cannot raise it, and never passes a sample above -42 dB. From Drumform Studio.
static constexpr int HEADROOM = 8;
static int startOf(const drumform_hit& hit) {
  const int end = std::min(hit.frames, DRUMFORM_PREROLL + DRUMFORM_RATE * 40 / 1000);
  const auto level = [&](int i) {
    float top = 0;
    for (int c = 0; c < hit.channels; c++) top = std::max(top, std::abs(hit.audio[i * hit.channels + c]));
    return top;
  };
  float top = 0;
  for (int i = 0; i < end; i++) top = std::max(top, level(i));
  const float gate = std::clamp(top * .0125f, .0003f, .008f);
  for (int i = 0; i < end; i++) if (level(i) > gate) return std::max(0, i - HEADROOM);
  return DRUMFORM_PREROLL - HEADROOM;
}

static std::shared_ptr<PadSample> convert(const HitPtr& hit, const PadRequest& request, double rate) {
  auto sample = std::make_shared<PadSample>();
  sample->rate = rate;
  sample->request = request;
  sample->request.settings.prompt = nullptr;
  sample->hit = hit;
  const int start = startOf(*hit); // skipping the silence before it makes the pad answer sooner
  std::vector<drumform::Vec> channels(hit->channels);
  for (int c = 0; c < hit->channels; c++)
    for (int i = start; i < hit->frames; i++) channels[c].push_back(hit->audio[i * hit->channels + c]);
  if (rate != DRUMFORM_RATE) channels = drumform::resample(channels, DRUMFORM_RATE / rate);
  for (int channel = 0; channel < 2; channel++) {
    auto audio = channels[std::min(channel, hit->channels - 1)];
    const size_t fade = std::min<size_t>(audio.size(), HEADROOM);
    for (size_t i = 0; i < fade; i++) audio[i] *= static_cast<double>(i) / fade;
    sample->audio[channel].assign(audio.begin(), audio.end());
  }
  return sample;
}

// The last take heard. It stays, because the window shows it.
static uint64_t lastStruck(const PadTakes& takes) {
  uint64_t last = 0;
  for (const auto& take : takes) if (take) last = std::max(last, take->struck->load());
  return last;
}

// Where a pad's next take goes: a free place, the oldest take from before a slider moved, or the take
// heard longest ago. Never one that is still fresh.
static int place(const PadTakes& takes) {
  const uint64_t last = lastStruck(takes);
  int best = -1;
  std::pair<bool, uint64_t> order;
  for (int i = 0; i < TAKES; i++) {
    if (!takes[i]) return i;
    const uint64_t struck = *takes[i]->struck;
    const bool stale = takes[i]->stale;
    if ((!struck && !stale) || (struck && struck == last)) continue;
    const auto key = std::make_pair(!stale, stale ? takes[i]->serial : struck);
    if (best < 0 || key < order) best = i, order = key;
  }
  return best;
}

int Kit::nextTake() const {
  int best = -1, fewest = 0;
  for (int pad = 0; pad < PADS; pad++) {
    const auto& slot = slots_[pad];
    if (!slot.wanted.reload || (alone_ && pad != selected_) || slot.stuck || !slot.anchor || !slot.error.empty() || slot.revision != slot.done) continue;
    int ready = fresh(pad);
    {
      std::lock_guard<std::mutex> guard(sampleMutex_);
      if (place(samples_[pad]) < 0) continue;
      // A pad whose sliders move always has work, so it takes turns with pads that run low.
      if (std::any_of(samples_[pad].begin(), samples_[pad].end(), [](const SamplePtr& s) { return s && s->stale; })) ready = std::min(ready, MOVING);
    }
    if (best < 0 || ready < fewest || (ready == fewest && slot.refilled < slots_[best].refilled)) best = pad, fewest = ready;
  }
  return best;
}

// When a take plays: the lowest goes first.
static std::pair<int, uint64_t> turn(const PadSample& take, uint64_t last) {
  const uint64_t struck = *take.struck;
  const bool stale = take.stale;
  if (!struck) return stale ? std::make_pair(1, ~take.serial) : std::make_pair(0, take.serial);
  if (struck == last) return {4, struck}; // never twice in a row while there is another
  return {stale ? 3 : 2, struck};
}

SamplePtr Kit::unfinished(int& pad) const {
  std::lock_guard<std::mutex> guard(sampleMutex_);
  SamplePtr best;
  std::pair<int, uint64_t> order;
  for (int i = 0; i < PADS; i++) {
    const auto& slot = slots_[i];
    if (!slot.wanted.reload || (alone_ && i != selected_) || slot.revision != slot.done) continue;
    const uint64_t last = lastStruck(samples_[i]);
    for (const auto& take : samples_[i]) {
      if (!take || take->rough || take->request.sameFinish(slot.wanted)) continue;
      const auto key = turn(*take, last);
      if (!best || key < order) best = take, order = key, pad = i;
    }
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
    // A knob that held the anchor may be on auto again.
    const auto& from = slot.anchored.settings;
    const float center = !(from.held >> i & 1) ? slot.anchor->controls[i] : from.frozen ? from.base[i] : slot.anchor->proposed[i];
    r.base[i] = i == DRUMFORM_WIDTH ? 0.f : static_cast<float>(std::clamp(center + stray, -3., 3.));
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
      std::array<std::shared_ptr<PadSample>, PADS> samples;
      for (int i = 0; i < PADS; i++) hits[i] = {slots_[i].hit, slots_[i].request};
      lock.unlock();
      for (int i = 0; i < PADS; i++) if (hits[i].first) samples[i] = convert(hits[i].first, hits[i].second, rate);
      lock.lock();
      for (int i = 0; i < PADS; i++) {
        if (!samples[i]) continue;
        samples[i]->stale = slots_[i].wanted.reload && !hits[i].second.sameSettings(slots_[i].wanted);
        publish(i, samples[i], true);
      }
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
      message_ = engine ? engine->name() : error;
      for (int pad = 0; engine && pad < PADS; pad++) {
        for (int i = 0; i < 3; i++) drumform_control_scale(engine->engine, pad, DRUMFORM_ATTACK + i, &times_[pad].center[i], &times_[pad].scale[i]);
        drumform_control_scale(engine->engine, pad, DRUMFORM_PITCH, &pitch_[pad][0], &pitch_[pad][1]);
      }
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
    if (!request.missing.empty()) std::snprintf(error, sizeof(error), "%s", request.missing.c_str());
    for (int attempt = 0; attempt < (extra ? 2 : 1) && !hit && request.missing.empty(); attempt++) {
      if (attempt) request = steady; // three stray times can be impossible together
      const auto settings = settingsOf(request);
      std::lock_guard<std::mutex> turn(engine->mutex);
      hit = wrap(drumform_render(engine->engine, &settings, cancel, &watch, error, sizeof(error)));
      engine->rename();
      if (!hit && cancel(&watch)) break;
    }
    const auto sample = hit && rate > 0 ? convert(hit, request, rate) : nullptr;
    const auto device = engine->name();
    lock.lock();
    if (configured_ == configured) message_ = device;
    auto& slot = slots_[pad];
    if (sample) sample->stale = slot.wanted.reload && !request.sameSettings(slot.wanted);
    if (!extra && sample) publish(pad, sample, true);
    if (extra) {
      const bool current = slot.wanted.reload && slot.revision == revision && configured_ == configured;
      if (current && sample) {
        publish(pad, sample, false);
        slot.refilled = sample->serial;
      } else if (current && next() < 0 && !quit_ && wanted.sameSettings(slot.wanted)) {
        slot.stuck = true;
        slot.error = error;
      }
    } else if (hit) {
      slot.hit = slot.anchor = hit;
      slot.request = slot.anchored = request;
      slot.stuck = false;
      slot.error.clear();
      slot.done = revision;
    } else if (slot.revision == revision && configured_ == configured && !quit_) {
      slot.error = error; // the last good hit keeps playing
      slot.done = revision;
    }
  }
}

// The finish needs no network, so it can follow a moving slider while the worker renders new takes.
void Kit::polish() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    int pad = 0;
    SamplePtr from;
    wake_.wait(lock, [&] { return quit_ || (from = unfinished(pad)); });
    if (quit_) return;
    PadRequest request = from->request; // the rest stays as it was rendered
    const auto& wanted = slots_[pad].wanted.settings;
    request.settings.semitones = wanted.semitones;
    request.settings.keep_envelope = wanted.keep_envelope;
    std::copy_n(wanted.timing, 3, request.settings.timing);
    std::copy_n(wanted.tone, 4, request.settings.tone);
    lock.unlock();
    const auto settings = settingsOf(request);
    const auto hit = wrap(drumform_refinish(from->hit.get(), &settings, nullptr, 0));
    const auto sample = hit ? convert(hit, request, from->rate) : nullptr;
    lock.lock();
    if (!sample) {
      from->rough = true;
      continue;
    }
    sample->struck = from->struck;
    sample->serial = from->serial;
    auto& slot = slots_[pad];
    std::lock_guard<std::mutex> guard(sampleMutex_);
    for (auto& take : samples_[pad]) {
      if (take != from) continue; // or it left meanwhile
      sample->stale = from->stale.load();
      if (slot.hit == from->hit) slot.hit = hit, slot.request = request; // the window shows it
      if (slot.followed == from) slot.followed = sample;
      take = sample;
      keep(sample);
    }
  }
}

// Needs the sample lock.
void Kit::keep(const SamplePtr& sample) {
  kept_.push_back(sample);
  // Two references are this list's and, for current samples, the array's.
  kept_.erase(std::remove_if(kept_.begin(), kept_.end(), [](const SamplePtr& s) { return s.use_count() == 1; }), kept_.end());
  published_++;
}

void Kit::publish(int pad, const std::shared_ptr<PadSample>& sample, bool alone) {
  std::lock_guard<std::mutex> lock(sampleMutex_);
  sample->serial = ++serial_;
  auto& takes = samples_[pad];
  const int index = alone ? 0 : place(takes);
  if (index < 0) return;
  if (alone) takes = {};
  takes[index] = sample;
  // Takes from before a slider moved go once two are up to date. While it keeps moving, the newest few stay.
  const auto current = std::count_if(takes.begin(), takes.end(), [](const SamplePtr& s) { return s && !s->stale; });
  const uint64_t last = lastStruck(takes);
  const auto newer = [&](const SamplePtr& take) { return std::count_if(takes.begin(), takes.end(), [&](const SamplePtr& s) { return s && s->serial > take->serial; }); };
  std::array<bool, TAKES> drop{};
  for (int i = 0; i < TAKES; i++)
    if (const auto& take = takes[i]; take && take->stale && !(*take->struck && *take->struck == last)) drop[i] = current >= 2 || newer(take) >= MOVING;
  for (int i = 0; i < TAKES; i++) if (drop[i]) takes[i].reset();
  keep(sample);
  wake_.notify_all(); // its finish may be behind already
}

void Kit::collect(Takes& current) {
  if (published_.load() == collected_ || !sampleMutex_.try_lock()) return;
  current = samples_;
  collected_ = published_.load();
  sampleMutex_.unlock();
}

SamplePtr Kit::strike(const Takes& takes, int pad) {
  const uint64_t last = lastStruck(takes[pad]);
  const SamplePtr* best = nullptr;
  std::pair<int, uint64_t> order;
  for (const auto& take : takes[pad]) {
    if (!take) continue;
    const auto key = turn(*take, last);
    if (!best || key < order) best = &take, order = key;
  }
  if (!best) return nullptr;
  *(*best)->struck = ++strikes_;
  return *best;
}
