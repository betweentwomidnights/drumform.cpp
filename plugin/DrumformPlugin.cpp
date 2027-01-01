#include "DrumformPlugin.h"
#include "IPlug_include_in_plug_src.h"
#include "IControls.h"
#include "Controls.h"
#include "ListPanel.h"
#include "Platform.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>

using namespace iplug;
using namespace igraphics;
namespace fs = std::filesystem;

namespace {
#if defined(VST3_API)
constexpr bool hostedPlugin = true;
#else
constexpr bool hostedPlugin = false;
#endif
constexpr int stateVersion = 3;
enum Tags { kStatus = 1, kProgress, kModelButton, kDownload, kDeviceChoice, kPrompt, kFineTune, kPrevious, kSeed, kWave, kSave, kNotes, kAbout, kDicePanel, kKitPanel,
            kPadTags, kPadReload = kPadTags + PADS, kTuneTo = kPadReload + PADS, kPadControls };

constexpr const char* padNotes[PADS] = {"C1", "D1", "D#1", "F#1", "C#2", "A1"}; // with middle C as C3
constexpr int knobs[11] = {DRUMFORM_ATTACK, DRUMFORM_BODY, DRUMFORM_DECAY, DRUMFORM_BASS, DRUMFORM_LOW_MID, DRUMFORM_UPPER_MID,
                           DRUMFORM_AIR, DRUMFORM_RING, DRUMFORM_PITCH, DRUMFORM_RESONANCE, DRUMFORM_CREST};
const std::initializer_list<const char*> detailNames[PADS] = {
  {"Micro", "Plain", "Needle"}, {"Needle", "Plain", "Micro"}, {"Needle", "Plain", "Micro"},
  {"Bridge", "Filament", "Lens", "Plain"}, {"Filament", "Bridge", "Lens", "Plain"}, {"Needle", "Plain"}};
constexpr double automatic = -3.1; // below the controls' range of -3 to 3
constexpr double noTarget = 31;    // below the pitch target's range of 32 to 146 Hz

int detailOf(const char* name) {
  static constexpr const char* order[] = {"Plain", "Micro", "Needle", "Bridge", "Filament", "Lens"};
  for (int i = 0; i < 6; i++) if (!std::strcmp(name, order[i])) return i;
  return DRUMFORM_DETAIL_AUTO;
}

// The General MIDI drum map, with each drum on the nearest pad.
int padForNote(int note) {
  switch (note) {
    case 35: case 36: return DRUMFORM_KICK;
    case 37: case 38: case 40: return DRUMFORM_SNARE;
    case 39: return DRUMFORM_CLAP;
    case 42: case 44: case 46: return DRUMFORM_HAT;
    case 49: case 51: case 52: case 53: case 55: case 57: case 59: return DRUMFORM_CYMBAL;
    default: return note >= 41 && note <= 81 ? DRUMFORM_PERC : -1;
  }
}

fs::path modelPointer() { return plug::applicationDataDirectory(PLUG_NAME) / "model.txt"; }
// Dice lists are settings, so they stay out of the music folder.
std::string diceFolder() { return plug::utf8(plug::applicationDataDirectory(PLUG_NAME) / "Dice"); }
fs::path dicePointer() { return plug::applicationDataDirectory(PLUG_NAME) / "dice.txt"; }
std::string firstLine(const fs::path& path) {
  std::ifstream file(path);
  std::string line;
  std::getline(file, line);
  return line;
}

// Layout, in points.
constexpr float left = 24, right = PLUG_WIDTH - 24, gutter = 12;
IRECT column(float top, float height, int count, int index) {
  const float width = (right - left - gutter * (count - 1)) / count;
  const float x = left + index * (width + gutter);
  return IRECT(x, top, x + width, top + height);
}
template <class Control> Control* at(const IRECT& bounds, Control* control) {
  control->SetTargetAndDrawRECTs(bounds);
  return control;
}

// The loudest sample in each of `count` slices.
std::vector<float> outline(const drumform_hit& hit, int count) {
  std::vector<float> peaks(count);
  for (int i = 0; i < hit.frames; i++) {
    float& peak = peaks[static_cast<size_t>(static_cast<int64_t>(i) * count / hit.frames)];
    for (int c = 0; c < hit.channels; c++) peak = std::max(peak, std::abs(hit.audio[i * hit.channels + c]));
  }
  return peaks;
}

void drawOutline(IGraphics& g, const IRECT& area, const std::vector<float>& peaks, const IColor& color) {
  const float width = area.W() / std::max<size_t>(1, peaks.size());
  for (size_t i = 0; i < peaks.size(); i++) {
    const float half = std::max(.5f, std::sqrt(peaks[i] / .8f) * area.H() / 2); // quiet tails stay visible
    g.FillRect(color, IRECT(area.L + i * width, area.MH() - half, area.L + i * width + std::max(1.f, width * .7f), area.MH() + half));
  }
}

// A thin line that fills while the model downloads.
class ProgressLine : public IControl {
public:
  explicit ProgressLine(const IRECT& bounds) : IControl(bounds) {}
  void setProgress(float progress) {
    if (std::abs(progress - progress_) < .001f) return;
    progress_ = progress;
    SetDirty(false);
  }
  void Draw(IGraphics& g) override {
    g.FillRect(ui::FrameSoft(), mRECT);
    g.FillRect(ui::Red(), mRECT.GetFromLeft(mRECT.W() * progress_));
  }

private:
  float progress_ = 0;
};

using Dropped = std::function<void(const std::vector<std::string>&)>;

// Takes files dropped between the other controls.
class DropTarget : public IControl {
public:
  DropTarget(const IRECT& bounds, Dropped dropped) : IControl(bounds), dropped_(std::move(dropped)) {}
  void Draw(IGraphics&) override {}
  void OnDrop(const char* path) override { dropped_({path}); }
  void OnDropMultiple(const std::vector<const char*>& paths) override { dropped_({paths.begin(), paths.end()}); }

private:
  Dropped dropped_;
};

// A switch for a parameter. The reload switch has dots for the takes that are ready.
class Switch : public IControl {
public:
  Switch(int param, const char* label, bool dots) : IControl(IRECT(), param), label_(label), dots_(dots) {}
  void setReady(int ready) {
    if (ready == ready_) return;
    ready_ = ready;
    SetDirty(false);
  }
  void Draw(IGraphics& g) override {
    const bool on = GetValue() > .5, filled = on || GetMouseIsOver();
    g.FillRoundRect(filled ? ui::Red() : ui::ButtonFill(), mRECT, ui::corner);
    g.DrawRoundRect(ui::Red(), mRECT, ui::corner);
    const auto line = mRECT.GetReducedFromLeft(10).GetReducedFromRight(10);
    g.DrawText(ui::Label(11.f, filled ? COLOR_BLACK : COLOR_WHITE, on && dots_ ? EAlign::Near : EAlign::Center), label_, line);
    if (!on || !dots_) return;
    for (int i = 0; i < TAKES - 1; i++) {
      const float x = line.R - 2 - (TAKES - 2 - i) * 8;
      if (i < ready_) g.FillCircle(COLOR_BLACK, x, line.MH(), 2.5f);
      else g.DrawCircle(COLOR_BLACK, x, line.MH(), 2.f);
    }
  }
  void OnMouseDown(float, float, const IMouseMod& mod) override {
    if (!mod.L) return;
    SetValue(GetValue() > .5 ? 0 : 1);
    SetDirty(true);
  }

private:
  const char* label_;
  bool dots_;
  int ready_ = 0;
};

// A pad: click to play and select it.
class PadControl : public DropTarget {
public:
  PadControl(int pad, std::function<void(int)> strike, Dropped dropped) : DropTarget(IRECT(), std::move(dropped)), pad_(pad), strike_(std::move(strike)) {}
  void setHit(const drumform_hit* hit) { peaks_ = hit ? outline(*hit, 40) : std::vector<float>{}; SetDirty(false); }
  void setLook(bool selected, bool busy, bool failed, bool reloads, bool oneDrum) {
    if (selected == selected_ && busy == busy_ && failed == failed_ && reloads == reloads_ && oneDrum == oneDrum_) return;
    selected_ = selected, busy_ = busy, failed_ = failed, reloads_ = reloads, oneDrum_ = oneDrum;
    SetDirty(false);
  }
  void flash() { flash_ = 1; SetDirty(false); }
  bool fade() { // called on the UI timer
    if (flash_ <= 0) return false;
    flash_ = std::max(0.f, flash_ - .15f);
    SetDirty(false);
    return true;
  }
  void Draw(IGraphics& g) override {
    g.FillRoundRect(flash_ > 0 ? IColor(255, 16 + static_cast<int>(90 * flash_), 16, 16) : ui::ButtonFill(), mRECT, ui::corner);
    g.DrawRoundRect(selected_ || GetMouseIsOver() ? ui::Red() : ui::Frame(), mRECT, ui::corner, nullptr, selected_ ? 2.f : 1.f);
    const auto inner = mRECT.GetPadded(-9.f);
    const auto top = inner.GetFromTop(18.f);
    const bool off = oneDrum_ && !selected_;
    g.DrawText(ui::Label(13.f, off ? ui::TextFaint() : COLOR_WHITE), drumform_instrument_name(pad_), top);
    g.DrawText(ui::Label(10.f, ui::TextFaint(), EAlign::Far), !oneDrum_ ? padNotes[pad_] : selected_ ? "any note" : "", top);
    if (reloads_ && !off) g.FillCircle(ui::Red(), top.R - (oneDrum_ ? 56 : 32), top.MH(), 3.f);
    drawOutline(g, inner.GetReducedFromTop(26.f), peaks_, busy_ ? ui::TextFaint() : selected_ ? ui::Red() : ui::TextDim());
    if (peaks_.empty() || failed_)
      g.DrawText(ui::Label(11.f, failed_ ? ui::Red() : ui::TextFaint(), EAlign::Center), failed_ ? "failed" : busy_ ? "waiting" : "", inner.GetReducedFromTop(26.f));
  }
  void OnMouseDown(float, float, const IMouseMod& mod) override { if (mod.L) strike_(pad_); }

private:
  int pad_;
  std::function<void(int)> strike_;
  std::vector<float> peaks_;
  bool selected_ = false, busy_ = false, failed_ = false, reloads_ = false, oneDrum_ = false;
  float flash_ = 0;
};

// The selected hit. Click to hear it, drag to take the WAV to a track or folder.
class WaveControl : public DropTarget {
public:
  WaveControl(std::function<void()> play, std::function<std::string()> file, Dropped dropped)
      : DropTarget(IRECT(), std::move(dropped)), play_(std::move(play)), file_(std::move(file)) {}
  void setHit(const drumform_hit* hit) {
    peaks_ = hit ? outline(*hit, static_cast<int>(mRECT.W() / 3)) : std::vector<float>{};
    seconds_ = hit ? hit->frames / static_cast<double>(DRUMFORM_RATE) : 0;
    SetDirty(false);
  }
  void Draw(IGraphics& g) override {
    g.FillRoundRect(ui::PanelDark(), mRECT, ui::corner);
    g.DrawRoundRect(GetMouseIsOver() && !peaks_.empty() ? ui::Red() : ui::FrameSoft(), mRECT, ui::corner);
    drawOutline(g, mRECT.GetPadded(-10.f), peaks_, ui::Red());
    if (peaks_.empty()) return;
    char length[24];
    std::snprintf(length, sizeof(length), "%.1f s", seconds_);
    const auto line = mRECT.GetPadded(-8.f).GetFromTop(14.f);
    g.DrawText(ui::Label(10.f, ui::TextDim(), EAlign::Far), length, line);
    if (GetMouseIsOver()) g.DrawText(ui::Label(10.f, ui::TextDim(), EAlign::Far), "drag out the wav", mRECT.GetPadded(-8.f).GetFromBottom(14.f));
  }
  void OnMouseDown(float x, float y, const IMouseMod& mod) override {
    pressed_ = mod.L && !peaks_.empty();
    x_ = x, y_ = y;
  }
  void OnMouseDrag(float x, float y, float, float, const IMouseMod&) override {
    if (!pressed_ || std::hypot(x - x_, y - y_) < 8.f) return;
    pressed_ = false;
    const auto path = file_();
    if (!path.empty()) GetUI()->InitiateExternalFileDragDrop(path.c_str(), mRECT);
  }
  void OnMouseUp(float, float, const IMouseMod&) override {
    if (pressed_) play_();
    pressed_ = false;
  }

private:
  std::function<void()> play_;
  std::function<std::string()> file_;
  std::vector<float> peaks_;
  double seconds_ = 0;
  bool pressed_ = false;
  float x_ = 0, y_ = 0;
};

// Credits over the whole window. A click anywhere but a link closes it.
class AboutPanel : public IControl {
public:
  explicit AboutPanel(const IRECT& window) : IControl(window) {}
  void Draw(IGraphics& g) override {
    g.FillRect(IColor(215, 0, 0, 0), mRECT);
    const auto box = panel();
    g.FillRoundRect(ui::PanelDark(), box, ui::corner);
    g.DrawRoundRect(ui::Frame(), box, ui::corner);
    const auto line = [&](float top, const IText& style, const char* text) {
      g.DrawText(style, text, IRECT(box.L + 24, box.T + top, box.R - 24, box.T + top + 24));
    };
    line(18, ui::Label(21.f, COLOR_WHITE), "drumform");
    line(18, ui::Label(11.f, ui::TextFaint(), EAlign::Far), PLUG_VERSION_STR);
    line(56, ui::Label(14.f, COLOR_WHITE), "model and sound by Sebastien Larivee");
    line(138, ui::Label(12.f), "c++ port and plug-in by " PLUG_MFR);
    line(214, ui::Label(10.5f, ui::TextFaint()), "MIT licensed. made with ggml and iPlug2.");
    for (int i = 0; i < 3; i++) {
      const bool over = i == over_;
      g.FillRoundRect(over ? ui::Red() : ui::ButtonFill(), link(i), ui::corner);
      g.DrawRoundRect(ui::Red(), link(i), ui::corner);
      g.DrawText(ui::Label(12.f, over ? COLOR_BLACK : COLOR_WHITE, EAlign::Center), links[i].label, link(i));
    }
  }
  void OnMouseOver(float x, float y, const IMouseMod&) override { hover(at(x, y)); }
  void OnMouseOut() override { hover(-1); }
  void OnMouseDown(float x, float y, const IMouseMod& mod) override {
    if (!mod.L) return;
    if (const int i = at(x, y); i >= 0) GetUI()->OpenURL(links[i].url);
    else Hide(true);
  }

private:
  struct Link { const char *label, *url; };
  static constexpr Link links[3] = {{"his drumform on github", "https://github.com/sebastienlarivee/drumform"},
                                    {"@eschatolocation on twitter", "https://twitter.com/eschatolocation"},
                                    {"drumform.cpp on github", PLUG_URL_STR}};
  IRECT panel() const { return mRECT.GetCentredInside(456, 252); }
  IRECT link(int i) const {
    const auto box = panel();
    const float x = box.L + 24 + (i == 1 ? 208 : 0), y = box.T + (i == 2 ? 168 : 88);
    return IRECT(x, y, x + 200, y + 32);
  }
  int at(float x, float y) const {
    for (int i = 0; i < 3; i++) if (link(i).Contains(x, y)) return i;
    return -1;
  }
  void hover(int i) {
    if (i == over_) return;
    over_ = i;
    GetUI()->SetMouseCursor(i >= 0 ? ECursor::HAND : ECursor::ARROW);
    SetDirty(false);
  }
  int over_ = -1;
};

void setText(IGraphics& g, int tag, const std::string& text, IColor color) {
  auto* control = static_cast<ITextControl*>(g.GetControlWithTag(tag));
  const auto shown = ui::FitText(g, control->GetText(), text, control->GetRECT().W());
  if (shown != control->GetStr()) control->SetStr(shown.c_str());
  if (color != control->GetText().mFGColor) {
    control->SetText(control->GetText().WithFGColor(color));
    control->SetDirty(false);
  }
  control->SetTooltip(shown == text ? "" : text.c_str());
}
} // namespace

Drumform::Drumform(const InstanceInfo& info) : Plugin(info, MakeConfig(kParams, 1)) {
#if defined(__APPLE__)
  GetParam(kDevice)->InitEnum("Device", 0, {"Metal", "CPU"});
#else
  GetParam(kDevice)->InitEnum("Device", 0, {"GPU", "CPU"});
#endif
  const auto shown = [](double value, WDL_String& text) {
    if (value < -3.05) text.Set("auto");
    else text.SetFormatted(16, "%+.1f", std::abs(value) < .05 ? 0. : value);
  };
  for (int pad = 0; pad < PADS; pad++) {
    drumform_request r;
    drumform_starter(&r, pad);
    pads_[pad].sound.prompt = r.prompt;
    pads_[pad].sound.seed = r.seed;
    std::string name = drumform_instrument_name(pad);
    name[0] = static_cast<char>(std::toupper(name[0]));
    const auto named = [&](const char* text) { return name + " " + text; };
    GetParam(param(pad, kAmount))->InitDouble(named("prompt strength").c_str(), r.amount * 100, 0, 160, 1, "%");
    GetParam(param(pad, kSuggest))->InitDouble(named("prompt reach").c_str(), r.suggest * 100, 0, 100, 1, "%");
    GetParam(param(pad, kWidth))->InitDouble(named("width").c_str(), r.width * 100, 0, 40, .1, "%", 0, "", IParam::ShapePowCurve(2.));
    GetParam(param(pad, kTranspose))->InitDouble(named("transpose").c_str(), 0, -12, 12, .5, "st");
    for (int i = 0; i < 11; i++) {
      std::string label = drumform_control_name(knobs[i]);
      std::replace(label.begin(), label.end(), '_', ' ');
      GetParam(param(pad, kControls + i))->InitDouble(named(label.c_str()).c_str(), automatic, automatic, 3, .1, "", 0, "",
                                                     IParam::ShapeLinear(), IParam::kUnitCustom, shown);
    }
    GetParam(param(pad, kDetail))->InitEnum(named("detail").c_str(), 0, detailNames[pad]);
    GetParam(param(pad, kTail))->InitEnum(named("tail").c_str(), pad == DRUMFORM_CYMBAL ? 1 : 0, {"Fixed", "Natural", "Motion"});
    static constexpr const char* times[] = {"attack edit", "body edit", "decay edit"};
    static constexpr const char* tones[] = {"bass edit", "low mid edit", "upper mid edit", "air edit"};
    for (int i = 0; i < 3; i++) GetParam(param(pad, kTiming + i))->InitDouble(named(times[i]).c_str(), 0, -50, 100, 1, "%");
    for (int i = 0; i < 4; i++) GetParam(param(pad, kTone + i))->InitDouble(named(tones[i]).c_str(), 0, -12, 12, .5, "dB");
    GetParam(param(pad, kLevel))->InitDouble(named("level").c_str(), 0, -40, 6, .5, "dB");
    GetParam(kReload + pad)->InitBool(named("reload").c_str(), false);
    GetParam(kVariation + pad)->InitDouble(named("variation").c_str(), 100, 0, 100, 1, "%");
  }
  GetParam(kOneDrum)->InitBool("One drum", false);
  GetParam(kFollow)->InitBool("Follow hits", false, "", IParam::kFlagCannotAutomate);
  for (int pad = 0; pad < PADS; pad++) {
    std::string name = drumform_instrument_name(pad);
    name[0] = static_cast<char>(std::toupper(name[0]));
    GetParam(kKeepTiming + pad)->InitBool((name + " keep timing").c_str(), false);
  }
  GetParam(kPitchTarget)->InitDouble("Kick pitch target", noTarget, noTarget, 146, 1, "", 0, "", IParam::ShapeLinear(), IParam::kUnitCustom,
                                     [](double value, WDL_String& text) {
    static constexpr const char* notes[] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
    if (value < noTarget + .5) text.Set("auto");
    else text.SetFormatted(16, "%.0f Hz %s", value, notes[std::lround(69 + 12 * std::log2(value / 440)) % 12]);
  });
  findModel();
  try {
    diceName_ = firstLine(dicePointer());
  } catch (const std::exception&) {
    // The built-in list, then.
  }
  mMakeGraphicsFunc = [this] { // the window starts OpenGL between here and OnUIOpen
    opening_ = graphicsTurn();
    return MakeGraphics(*this, PLUG_WIDTH, PLUG_HEIGHT, PLUG_FPS, 1.f);
  };
  mLayoutFunc = [this](IGraphics* g) { layout(*g); };
}

// ---- what each pad plays ----

PadRequest Drumform::request(int pad) const {
  PadRequest q;
  auto& r = q.settings;
  const auto value = [&](int which) { return GetParam(param(pad, which))->Value(); };
  drumform_defaults(&r, pad);
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    const auto& sound = pads_[pad].sound;
    q.prompt = sound.prompt;
    r.seed = sound.seed;
    r.style_seed = sound.styleSeed;
    r.dips = sound.dips;
    r.frozen = sound.frozen;
    std::copy(sound.base.begin(), sound.base.end(), r.base);
    r.pinned = sound.pinned;
    std::copy(sound.pinTimes.begin(), sound.pinTimes.end(), r.pin_times);
    std::copy(sound.pinLevels.begin(), sound.pinLevels.end(), r.pin_levels);
    q.adapter = sound.adapter;
    if (!sound.fineTune.empty() && !sound.adapter)
      q.missing = "this sound needs the fine-tune " + (sound.fineTuneName.empty() ? sound.fineTune.substr(0, 12) : sound.fineTuneName) + ". drop its .safetensors file here.";
  }
  q.reload = GetParam(kReload + pad)->Bool();
  q.variation = GetParam(kVariation + pad)->Value() / 100;
  r.amount = value(kAmount) / 100;
  r.suggest = value(kSuggest) / 100;
  r.width = value(kWidth) < .299 ? 0 : std::clamp(value(kWidth) / 100, .003, .4);
  r.semitones = value(kTranspose);
  r.keep_envelope = GetParam(kKeepTiming + pad)->Bool();
  for (int i = 0; i < 11; i++)
    if (const double v = value(kControls + i); v > -3.05) {
      r.held |= 1u << knobs[i];
      r.knobs[knobs[i]] = static_cast<float>(std::clamp(v, -3., 3.));
    }
  const auto* detail = GetParam(param(pad, kDetail));
  r.detail = detailOf(detail->GetDisplayText(detail->Int()));
  if (pad == DRUMFORM_CYMBAL) r.tail = GetParam(param(pad, kTail))->Int();
  for (int i = 0; i < 3; i++) r.timing[i] = value(kTiming + i);
  for (int i = 0; i < 4; i++) r.tone[i] = value(kTone + i);
  const double target = GetParam(kPitchTarget)->Value();
  if (pad == DRUMFORM_KICK && target > noTarget + .5 && !r.semitones && !(r.held >> DRUMFORM_PITCH & 1)) r.hz = std::max(target, 32.);
  return q;
}

void Drumform::publish() {
  kit_.select(selected_, GetParam(kOneDrum)->Bool());
  for (int pad = 0; pad < PADS; pad++) kit_.set(pad, request(pad));
}

// While a pad reloads, its sound is the take it played last. Switching reload off keeps that one.
void Drumform::followTakes() {
  for (int i = 0; i < PADS; i++) {
    const auto take = kit_.heard(i);
    if (!take) continue;
    const auto& r = take->request.settings;
    auto& sound = pads_[i].sound;
    if (sound.seed == r.seed && sound.frozen == (r.frozen != 0) && (!r.frozen || std::equal(sound.base.begin(), sound.base.end(), r.base))) continue;
    remember(i, false);
    {
      std::lock_guard<std::mutex> lock(padsMutex_);
      sound.seed = r.seed;
      sound.frozen = r.frozen != 0;
      std::copy_n(r.base, DRUMFORM_CONTROLS, sound.base.begin());
    }
    if (auto* g = GetUI(); g && i == selected_ && g->GetControlWithTag(kNotes)) {
      auto* seed = static_cast<ui::TextField*>(g->GetControlWithTag(kSeed));
      seed->SetStr(std::to_string(sound.seed).c_str());
      seed->SetDirty(false);
      g->GetControlWithTag(kPrevious)->SetDisabled(false);
    }
  }
}

void Drumform::remember(int index, bool params) {
  auto& pad = pads_[index];
  Past past{pad.sound, {}};
  if (params) {
    for (int i = 0; i < kPadParams; i++) past.params.push_back(GetParam(param(index, i))->Value());
    for (const int id : {kReload + index, kVariation + index, kKeepTiming + index, int(kPitchTarget)}) past.params.push_back(GetParam(id)->Value());
  }
  pad.history.push_back(std::move(past));
  if (pad.history.size() > 200) pad.history.erase(pad.history.begin());
}

void Drumform::setParam(int id, double value) {
  auto* target = GetParam(id);
  const double normalized = target->ToNormalized(std::clamp(value, target->GetMin(), target->GetMax()));
  if (std::abs(normalized - target->GetNormalized()) < 1e-12) return;
  BeginInformHostOfParamChangeFromUI(id);
  SendParameterValueFromUI(id, normalized);
  EndInformHostOfParamChangeFromUI(id);
  if (auto* g = GetUI()) g->ForControlWithParam(id, [&](IControl* c) { c->SetValueFromDelegate(normalized); });
}

// Pushed sliders come back when the drag does.
double Drumform::moveTime(int pad, int which, double value, bool start) {
  if (start) for (int i = 0; i < 3; i++) grabbed_[i] = GetParam(param(pad, kControls + i))->Value();
  drumform::Times times;
  if (!kit_.times(pad, times)) return value;
  std::array<bool, 3> held;
  std::array<float, 3> z;
  for (int i = 0; i < 3; i++) held[i] = i == which || grabbed_[i] > -3.05, z[i] = static_cast<float>(i == which ? value : grabbed_[i]);
  times.fit(held, z.data(), which);
  for (int i = 0; i < 3; i++) if (held[i] && i != which) setParam(param(pad, kControls + i), z[i]);
  return z[which];
}

void Drumform::setSound(std::string prompt, uint32_t seed) {
  auto& pad = pads_[selected_];
  audition_ = selected_;
  notice_.clear();
  if (prompt == pad.sound.prompt && seed == pad.sound.seed) return;
  remember(selected_, false);
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    pad.sound.prompt = std::move(prompt);
    pad.sound.seed = seed;
    pad.sound.frozen = false; // that belonged to the take before
  }
  showPad();
}

static std::mt19937& generator() {
  static std::mt19937 engine(std::random_device{}());
  return engine;
}

// Every prompt for this pad comes up once before any repeats. The seed stays, so the prompt is the only change.
void Drumform::rollPrompt() {
  auto& pad = pads_[selected_];
  const auto list = dice()[selected_];
  if (list != pad.deckFrom) pad.deck.clear(), pad.deckFrom = list;
  for (int round = 0; round < 2; round++) {
    if (pad.deck.empty()) {
      pad.deck = list;
      std::shuffle(pad.deck.begin(), pad.deck.end(), generator());
    }
    while (!pad.deck.empty()) {
      const std::string prompt = pad.deck.back();
      pad.deck.pop_back();
      if (prompt == pad.sound.prompt) continue;
      setSound(prompt, pad.sound.seed);
      return;
    }
  }
  notice_ = "the dice has no other prompts for this drum. add some with the ... button.";
  problem_ = false;
}
void Drumform::rollSeed() {
  setSound(pads_[selected_].sound.prompt, std::uniform_int_distribution<uint32_t>(0, 9999999)(generator()));
}
void Drumform::previousSound() {
  auto& pad = pads_[selected_];
  if (pad.history.empty()) return;
  const auto past = std::move(pad.history.back());
  pad.history.pop_back();
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    pad.sound = past.sound;
  }
  setParam(kReload + selected_, 0); // or the next strike would leave it again
  if (!past.params.empty()) {
    for (int i = 0; i < kPadParams; i++) setParam(param(selected_, i), past.params[i]);
    setParam(kReload + selected_, past.params[kPadParams]);
    setParam(kVariation + selected_, past.params[kPadParams + 1]);
    setParam(kKeepTiming + selected_, past.params[kPadParams + 2]);
    if (selected_ == DRUMFORM_KICK) setParam(kPitchTarget, past.params[kPadParams + 3]);
  }
  audition_ = selected_;
  showPad();
}
void Drumform::resetControls() {
  for (int i = 0; i < 11; i++) setParam(param(selected_, kControls + i), automatic);
  if (selected_ == DRUMFORM_KICK) setParam(kPitchTarget, noTarget);
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    auto& sound = pads_[selected_].sound;
    Sound plain;
    plain.prompt = sound.prompt;
    plain.seed = sound.seed;
    plain.fineTune = sound.fineTune;
    plain.fineTuneName = sound.fineTuneName;
    plain.adapter = sound.adapter;
    sound = plain;
  }
  showPad();
}
void Drumform::holdControls() {
  const auto hit = kit_.hit(selected_);
  if (!hit) return;
  const bool pitched = request(selected_).settings.hz > 0; // the target decides
  for (int i = 0; i < 11; i++) {
    const int id = param(selected_, kControls + i);
    if (GetParam(id)->Value() < -3.05 && !(pitched && knobs[i] == DRUMFORM_PITCH)) setParam(id, hit->controls[knobs[i]]);
  }
}

// ---- presets and kits ----

PadPreset Drumform::preset(int pad) const {
  PadPreset p;
  p.request = request(pad);
  p.level = GetParam(param(pad, kLevel))->Value();
  p.fineTune = pads_[pad].sound.fineTune;
  p.fineTuneName = pads_[pad].sound.fineTuneName;
  return p;
}

// Puts a preset on its drum's pad.
void Drumform::load(const PadPreset& preset) {
  const auto& r = preset.request.settings;
  const int pad = r.instrument;
  remember(pad, true);
  Sound sound;
  sound.prompt = preset.request.prompt;
  sound.seed = r.seed;
  sound.styleSeed = r.style_seed;
  sound.fineTune = preset.fineTune;
  sound.fineTuneName = preset.fineTuneName;
  sound.dips = r.dips;
  sound.pinned = r.pinned;
  std::copy_n(r.pin_times, 3, sound.pinTimes.begin());
  std::copy_n(r.pin_levels, 4, sound.pinLevels.begin());
  // Studio freezes controls that someone locked, so hold them here too, where they can be seen and
  // let go. Ours are the controls of one take, and the next one should get its own.
  const bool hold = r.frozen && !preset.ours;
  sound.frozen = r.frozen && !hold;
  if (sound.frozen) std::copy_n(r.base, DRUMFORM_CONTROLS, sound.base.begin());

  setParam(param(pad, kAmount), r.amount * 100);
  setParam(param(pad, kSuggest), r.suggest * 100);
  setParam(param(pad, kWidth), r.width * 100);
  setParam(param(pad, kTranspose), r.semitones);
  setParam(kKeepTiming + pad, r.keep_envelope);
  if (pad == DRUMFORM_KICK) setParam(kPitchTarget, r.hz > 0 ? r.hz : noTarget);
  for (int i = 0; i < 11; i++) {
    const int c = knobs[i];
    const bool pitched = r.hz > 0 && c == DRUMFORM_PITCH; // the target decides
    setParam(param(pad, kControls + i), r.held >> c & 1 ? r.knobs[c] : hold && !pitched ? r.base[c] : automatic);
  }
  auto* detail = GetParam(param(pad, kDetail));
  for (int i = 0; i < detail->NDisplayTexts(); i++)
    if (r.detail == detailOf(detail->GetDisplayText(i)) || (r.detail < 0 && !i)) setParam(param(pad, kDetail), i);
  setParam(param(pad, kTail), r.tail >= 0 ? r.tail : pad == DRUMFORM_CYMBAL ? 1 : 0);
  for (int i = 0; i < 3; i++) setParam(param(pad, kTiming + i), r.timing[i]);
  for (int i = 0; i < 4; i++) setParam(param(pad, kTone + i), r.tone[i]);
  setParam(kReload + pad, preset.request.reload);
  if (preset.ours) {
    setParam(param(pad, kLevel), preset.level);
    setParam(kVariation + pad, preset.request.variation * 100);
  }
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    pads_[pad].sound = sound;
  }
  findFineTunes();
}

void Drumform::openFiles(const std::vector<std::string>& paths) {
  std::string failed;
  int opened = 0, last = selected_;
  for (const auto& path : paths) {
    try {
      std::error_code error;
      if (fs::is_directory(fs::u8path(path), error)) {
        for (const auto& preset : readKit(path)) load(preset), opened++;
      } else if (fs::u8path(path).extension() == ".safetensors") {
        const auto tune = addFineTune(plug::utf8(plug::studioKitDirectory()), path);
        last = drumform_adapter_instrument(tune.adapter.get());
        useFineTune(last, tune);
        findFineTunes();
        opened++;
      } else {
        const auto preset = readPreset(path);
        load(preset);
        last = preset.request.settings.instrument;
        opened++;
      }
      notice_ = "opened " + plug::utf8(fs::u8path(path).filename());
    } catch (const std::exception& problem) {
      failed = problem.what();
    }
  }
  if (opened > 1 && paths.size() > 1) notice_ = "opened " + std::to_string(opened) + " sounds";
  if (!failed.empty()) notice_ = failed;
  problem_ = !failed.empty();
  if (opened == 1) {
    const auto notice = notice_;
    selectPad(last);
    notice_ = notice;
    audition_ = selected_;
  }
  showPad();
}

void Drumform::chooseFile() {
  WDL_String name, path(outputFolder().c_str());
  GetUI()->PromptForFile(name, path, EFileAction::Open, "wav json", [this](const WDL_String& chosen, const WDL_String&) {
    if (chosen.GetLength()) openFiles({chosen.Get()});
  });
}

void Drumform::saveKitAs(const std::string& typed) {
  try {
    if (GetParam(kOneDrum)->Bool()) throw std::runtime_error("Switch one drum off first, so that all six pads render");
    publish();
    std::array<PadPreset, PADS> presets;
    std::array<HitPtr, PADS> hits;
    for (int i = 0; i < PADS; i++) {
      presets[i] = preset(i);
      hits[i] = kit_.busy(i) || !kit_.error(i).empty() ? nullptr : kit_.hit(i);
    }
    notice_ = "saved the kit " + saveKit(outputFolder("Kits"), typed, presets, hits);
    problem_ = false;
  } catch (const std::exception& problem) {
    notice_ = problem.what();
    problem_ = true;
  }
}

// ---- fine-tunes ----

void Drumform::useFineTune(int pad, const FineTune& tune) {
  remember(pad, false);
  std::lock_guard<std::mutex> lock(padsMutex_);
  auto& sound = pads_[pad].sound;
  sound.adapter = tune.adapter;
  sound.fineTune = tune.adapter ? drumform_adapter_id(tune.adapter.get()) : "";
  sound.fineTuneName = tune.name;
  if (tune.adapter) sound.styleSeed = -1; // it has its own timbre
}

void Drumform::findFineTunes() {
  const auto lost = [](const Pad& pad) { return !pad.sound.fineTune.empty() && !pad.sound.adapter; };
  if (std::none_of(pads_.begin(), pads_.end(), lost)) return;
  try {
    const auto found = fineTunes(plug::utf8(plug::studioKitDirectory()));
    std::lock_guard<std::mutex> lock(padsMutex_);
    for (auto& pad : pads_)
      for (const auto& tune : found)
        if (lost(pad) && pad.sound.fineTune == drumform_adapter_id(tune.adapter.get())) pad.sound.adapter = tune.adapter, pad.sound.fineTuneName = tune.name;
  } catch (const std::exception&) {
    // The pad says what it needs.
  }
}

void Drumform::fineTuneMenu(IPopupMenu& menu) {
  listed_.clear();
  try {
    for (auto& tune : fineTunes(plug::utf8(plug::studioKitDirectory())))
      if (drumform_adapter_instrument(tune.adapter.get()) == selected_) listed_.push_back(std::move(tune));
  } catch (const std::exception&) {
    // None, then.
  }
  const auto& current = pads_[selected_].sound.fineTune;
  const auto add = [&](const char* name, bool checked) { menu.AddItem(name, -1, checked ? IPopupMenu::Item::kChecked : IPopupMenu::Item::kNoFlags); };
  add("no fine-tune", current.empty());
  for (const auto& tune : listed_) add(tune.name.c_str(), current == drumform_adapter_id(tune.adapter.get()));
  menu.AddSeparator();
  menu.AddItem("add a file...");
  menu.AddItem("open the folder");
}

void Drumform::chooseFineTune(int item) {
  const int count = static_cast<int>(listed_.size());
  if (item <= count) {
    useFineTune(selected_, item ? listed_[item - 1] : FineTune{});
    findFineTunes();
    notice_.clear();
    audition_ = selected_;
    showPad();
  } else if (item == count + 2) {
    WDL_String name, path;
    GetUI()->PromptForFile(name, path, EFileAction::Open, "safetensors", [this](const WDL_String& chosen, const WDL_String&) {
      if (chosen.GetLength()) openFiles({chosen.Get()});
    });
  } else if (item == count + 3) openFolder(plug::utf8(plug::studioKitDirectory()));
}

// ---- the dice's lists ----

DiceList Drumform::dice() {
  if (diceName_.empty()) return builtInDice();
  try {
    return readDice(diceFolder(), diceName_);
  } catch (const std::exception& problem) { // such as a list that was deleted or renamed
    notice_ = problem.what();
    problem_ = true;
    diceName_.clear();
    return builtInDice();
  }
}

// The choice is for every project, like the lists.
void Drumform::chooseDice(const std::string& name) {
  diceName_ = name;
  try {
    fs::create_directories(dicePointer().parent_path());
    std::ofstream(dicePointer(), std::ios::trunc) << name << '\n';
  } catch (const std::exception&) {
    // It still applies to this window.
  }
}

// The built-in list stays as it is. Editing it starts a list of your own.
void Drumform::editDice(const std::function<void(DiceList&)>& edit) {
  try {
    auto list = dice();
    edit(list);
    const auto folder = diceFolder();
    const auto name = diceName_.empty() ? freeName("my dice", diceNames(folder)) : diceName_;
    writeDice(folder, name, list);
    if (name != diceName_) chooseDice(name);
  } catch (const std::exception& problem) {
    notice_ = problem.what();
    problem_ = true;
  }
}

// ---- the model file ----

void Drumform::findModel() {
  try {
    fs::path model = plug::environmentPath("DRUMFORM_MODEL");
    if (model.empty()) model = fs::u8path(firstLine(modelPointer()));
    std::vector<fs::path> folders = {plug::applicationDataDirectory(PLUG_NAME) / "models", plug::moduleDirectory()};
    if (const std::string development = DRUMFORM_DEV_MODELS; !development.empty()) folders.push_back(fs::u8path(development));
    std::error_code error;
    for (const auto& folder : folders)
      for (const char* type : {"f16", "f32", "q8_0"}) {
        const auto file = folder / ("drumform-v1-" + std::string(type) + ".gguf");
        if (!fs::is_regular_file(model, error) && fs::is_regular_file(file, error)) model = file;
      }
    if (fs::is_regular_file(model, error)) model_ = model;
  } catch (const std::exception& error) {
    notice_ = error.what();
  }
}

void Drumform::downloadModel() {
  if (download_.running()) return download_.stop();
  notice_.clear();
  try {
    download_.start(plug::applicationDataDirectory(PLUG_NAME) / "models");
  } catch (const std::exception& problem) {
    notice_ = problem.what();
    problem_ = true;
  }
}

void Drumform::configureKit() {
  if (!model_.empty()) kit_.configure(plug::utf8(model_), GetParam(kDevice)->Int() == 1 ? "cpu" : "");
}

void Drumform::chooseModel() {
  auto* g = GetUI();
  WDL_String name, path(plug::utf8(model_.parent_path()).c_str());
  g->PromptForFile(name, path, EFileAction::Open, "gguf", [this](const WDL_String& chosen, const WDL_String&) {
    if (!chosen.GetLength()) return;
    model_ = fs::u8path(chosen.Get());
    notice_.clear();
    try {
      fs::create_directories(modelPointer().parent_path());
      std::ofstream(modelPointer(), std::ios::trunc) << plug::utf8(model_) << '\n';
    } catch (const std::exception&) {
      // It still applies to this window.
    }
  });
}

// ---- files ----

std::string Drumform::outputFolder(const char* inside) const {
  const auto folder = plug::musicDirectory() / PLUG_NAME;
  return plug::utf8(inside ? folder / inside : folder);
}

std::string Drumform::savedFile(int index) {
  auto& pad = pads_[index];
  const auto hit = kit_.hit(index);
  if (!hit) return {};
  std::error_code error;
  if (pad.saved == hit && fs::is_regular_file(fs::u8path(pad.savedPath), error)) return pad.savedPath;
  try {
    pad.savedPath = saveHit(outputFolder(), preset(index), *hit);
    pad.saved = hit;
    notice_ = "saved " + plug::utf8(fs::u8path(pad.savedPath).filename());
    problem_ = false;
    return pad.savedPath;
  } catch (const std::exception& problem) {
    notice_ = problem.what();
    problem_ = true;
    return {};
  }
}

void Drumform::openFolder(const std::string& folder) {
  try {
    fs::create_directories(fs::u8path(folder));
    WDL_String path(folder.c_str());
    GetUI()->RevealPathInExplorerOrFinder(path);
  } catch (const std::exception& problem) {
    notice_ = problem.what();
    problem_ = true;
  }
}

// ---- the window ----

void Drumform::layout(IGraphics& graphics) {
  using namespace ui;
  auto* g = &graphics;
  g->LoadFont(font, ROBOTO_FN);
  g->AttachPanelBackground(Background());
  g->EnableMouseOver(true);
  g->EnableTooltips(true);
  const auto dropped = [this](const std::vector<std::string>& paths) { openFiles(paths); };
  g->AttachControl(new DropTarget(g->GetBounds(), dropped));
  g->AttachControl(new ITextControl(IRECT(left, 14, left + 96, 44), "drumform", Label(21.f, COLOR_WHITE)));
  g->AttachControl(at(IRECT(left + 104, 19, left + 162, 43), new Button([g](IControl*) { g->GetControlWithTag(kAbout)->Hide(false); }, "about", Button::Icon::none, 11.f)))
      ->SetTooltip("Who made Drumform");
  const auto open = [g](int tag) { static_cast<ListPanel*>(g->GetControlWithTag(tag))->Open(); };
  g->AttachControl(at(IRECT(left + 170, 19, left + 228, 43), new Button([open](IControl*) { open(kKitPanel); }, "kits", Button::Icon::none, 11.f)))
      ->SetTooltip("Save all six pads, or load them");
  g->AttachControl(at(IRECT(left + 236, 19, left + 316, 43), new Switch(kOneDrum, "one drum", false)))
      ->SetTooltip("Every note plays the selected drum, and only that one renders. For a pad of a Drum Rack.");
  g->AttachControl(at(IRECT(left + 324, 19, left + 404, 43), new Switch(kFollow, "follow hits", false)))
      ->SetTooltip("Show each drum as it is hit. It holds still while the mouse is below the pads.");
  g->AttachControl(at(IRECT(right - 300, 17, right - 150, 43), new Button([this](IControl*) { chooseModel(); }, "model...", Button::Icon::none, 11.f)), kModelButton);
  g->AttachControl(at(IRECT(right - 138, 17 - labelPitch, right, 43), new Choice(kDevice, "")), kDeviceChoice)
      ->SetTooltip("A hit takes well under a second on a recent GPU, and several seconds on the CPU");
  // In place of the device, which matters once there is a model.
  g->AttachControl(at(IRECT(right - 138, 17, right, 43), new Button([this](IControl*) { downloadModel(); }, "", Button::Icon::none, 11.f)), kDownload)
      ->SetTooltip("Gets drumform-v1-f16.gguf from thepatch/drumform-v1-GGUF on Hugging Face, once for every window and project");
  g->AttachControl(new ITextControl(IRECT(left, 47, right, 67), "", Label(12.f, COLOR_WHITE)), kStatus);
  g->AttachControl(new ProgressLine(IRECT(left, 69, right, 71)), kProgress)->Hide(true);

  for (int pad = 0; pad < PADS; pad++)
    g->AttachControl(at(column(76, 96, PADS, pad), new PadControl(pad, [this](int p) { selectPad(p); chosen_ = std::chrono::steady_clock::now(); clicked_ |= 1u << p; }, dropped)), kPadTags + pad);

  // The selected pad.
  g->AttachControl(at(IRECT(left, 184, right - 404, 216), new TextField("", "describe the sound, or leave it to the seed", 240,
                                                                        [this](const char* text) { setSound(text, pads_[selected_].sound.seed); })), kPrompt)
      ->SetTooltip("Materials, rooms, genres, machines, moods. Press enter to hear it.");
  g->AttachControl(at(IRECT(right - 396, 184, right - 304, 216), new MenuButton([this](IPopupMenu& menu) { fineTuneMenu(menu); }, [this](int item) { chooseFineTune(item); }, 11.f)), kFineTune)
      ->SetTooltip("Use a fine-tune for this drum, made with Drumform's training script. You can also drop its .safetensors file on the window.");
  g->AttachControl(at(IRECT(right - 296, 184, right - 264, 216), new Button([this](IControl*) { rollPrompt(); }, "", Button::Icon::dice)))
      ->SetTooltip("A prompt idea for this drum. The seed stays the same.");
  g->AttachControl(at(IRECT(right - 256, 184, right - 224, 216), new Button([open](IControl*) { open(kDicePanel); }, "...")))
      ->SetTooltip("Edit the dice's prompts for this drum");
  g->AttachControl(at(IRECT(right - 212, 184, right - 180, 216), new Button([this](IControl*) { previousSound(); }, "<")), kPrevious)
      ->SetTooltip("Back to the previous prompt and seed");
  g->AttachControl(at(IRECT(right - 172, 184, right - 88, 216), new TextField("", "seed", 10, [this](const char* text) {
    char* end = nullptr;
    const unsigned long long seed = std::strtoull(text, &end, 10);
    if (*text >= '0' && *text <= '9' && !*end && seed <= 2147483647ull) setSound(pads_[selected_].sound.prompt, static_cast<uint32_t>(seed));
    else showPad();
  })), kSeed)->SetTooltip("The same seed, prompt and controls give the same hit");
  g->AttachControl(at(IRECT(right - 80, 184, right, 216), new Button([this](IControl*) { rollSeed(); }, "new take", Button::Icon::none, 11.f)))
      ->SetTooltip("Another hit from the same prompt, with a new seed");

  const float side = right - 178;
  g->AttachControl(at(IRECT(left, 226, side - 12, 322), new WaveControl([this] { clicked_ |= 1u << selected_; }, [this] { return savedFile(selected_); }, dropped)), kWave);
  g->AttachControl(at(IRECT(side, 296, side + 54, 322), new Button([this](IControl*) { savedFile(selected_); }, "save", Button::Icon::none, 11.f)), kSave)
      ->SetTooltip("Save this hit in Music/Drumform. Drumform Studio can open the file and recall its settings.");
  g->AttachControl(at(IRECT(side + 62, 296, side + 116, 322), new Button([this](IControl*) { chooseFile(); }, "open", Button::Icon::none, 11.f)))
      ->SetTooltip("Open a saved hit or a Drumform Studio preset. You can also drop files, or a folder of them, on the window.");
  g->AttachControl(at(IRECT(side + 124, 296, right, 322), new Button([this](IControl*) { openFolder(outputFolder()); }, "folder", Button::Icon::none, 11.f)));

  const auto heading = [&](float top, const char* title, const char* help) {
    g->AttachControl(new IPanelControl(IRECT(left, top, right, top + 1), FrameSoft()));
    g->AttachControl(new ITextControl(IRECT(left, top + 7, left + 84, top + 29), title, Label(14.f, COLOR_WHITE)));
    g->AttachControl(new ITextControl(IRECT(left + 86, top + 7, right - 176, top + 29), help, Label(10.5f)));
  };
  heading(379, "controls", "auto follows the prompt and seed. drag to hold a value, double-click to let go.");
  heading(585, "finish", "edits to the finished hit, without running the network again.");
  g->AttachControl(at(IRECT(right - 168, 386, right - 88, 408), new Button([this](IControl*) { holdControls(); }, "hold all", Button::Icon::none, 11.f)))
      ->SetTooltip("Hold every control where this hit has it, so new takes and prompts keep its shape");
  g->AttachControl(at(IRECT(right - 80, 386, right, 408), new Button([this](IControl*) { resetControls(); }, "all auto", Button::Icon::none, 11.f)))
      ->SetTooltip("Let every control follow the prompt and seed again");
  struct Row { int which; const char* label; const char* tip; };
  static constexpr Row first[] = {
    {kAmount, "prompt strength", "How strongly the prompt colors the sound"},
    {kSuggest, "prompt reach", "How far the prompt moves the controls that are on auto"},
    {kWidth, "width", "Stereo width. Zero is mono."},
    {kTranspose, "transpose", "Play the hit higher or lower"}};
  static constexpr Row controls[] = {
    {kControls, "attack", "Time to the peak. Attack, body and decay push each other, as they have to come in that order."}, {kControls + 1, "body", "When half of the sound is over. Attack, body and decay push each other."},
    {kControls + 2, "decay", "When nearly all of the sound is over. Attack, body and decay push each other."}, {kControls + 3, "bass", "Energy at the bottom"},
    {kControls + 4, "low mid", "Warmth and weight"}, {kControls + 5, "upper mid", "Presence"},
    {kControls + 6, "air", "Energy at the top"}, {kControls + 7, "ring", "Tone against noise"},
    {kControls + 8, "pitch", "The lowest strong pitch"}, {kControls + 9, "resonance", "How narrow the peaks are"},
    {kControls + 10, "punch", "Peak against average level"}};
  static constexpr Row finish[] = {
    {kTiming, "attack", "Stretch or shorten the attack"}, {kTiming + 1, "body", "Stretch or shorten the body"},
    {kTiming + 2, "decay", "Stretch or shorten the decay"}, {kLevel, "level", "This pad's level in the kit"},
    {kTone, "bass", "Turn the bass up or down"}, {kTone + 1, "low mid", "Turn the low mids up or down"},
    {kTone + 2, "upper mid", "Turn the upper mids up or down"}, {kTone + 3, "air", "Turn the top up or down"}};
  for (int pad = 0; pad < PADS; pad++) {
    const std::string group = "pad" + std::to_string(pad);
    const auto add = [&](const Row* rows, int count, float top, bool automaticRows) {
      for (int i = 0; i < count; i++)
        g->AttachControl(at(column(top + (i / 4) * 46, 40, 4, i % 4), new Slider(param(pad, rows[i].which), rows[i].label, automaticRows)),
                         kPadControls + pad * kPadParams + rows[i].which, group.c_str())->SetTooltip(rows[i].tip);
    };
    for (int i = 0; i < 4; i++)
      g->AttachControl(at(column(332, 40, 5, i), new Slider(param(pad, first[i].which), first[i].label)), kPadControls + pad * kPadParams + first[i].which, group.c_str())
          ->SetTooltip(first[i].tip);
    add(controls, 11, 418, true);
    for (int i = 0; i < 3; i++) {
      ui::Slider::Link link;
      link.move = [this, pad, i](double value, bool start) { return moveTime(pad, i, value, start); };
      link.undo = [this, pad, i] { for (int j = 0; j < 3; j++) if (j != i) setParam(param(pad, kControls + j), grabbed_[j]); };
      link.show = [this, pad, i](double value) {
        drumform::Times times;
        char text[32];
        if (!kit_.times(pad, times)) return std::string();
        const double ms = times.ms(i, value);
        std::snprintf(text, sizeof(text), ms < 9.95 ? "%.1f ms" : "%.0f ms", ms);
        return std::string(text);
      };
      static_cast<ui::Slider*>(g->GetControlWithTag(kPadControls + pad * kPadParams + kControls + i))->SetLink(std::move(link));
    }
    add(finish, 8, 622, false);
    g->AttachControl(at(column(329, 42, 5, 4), new Choice(param(pad, kDetail), "detail")), kNoTag, group.c_str())
        ->SetTooltip("How the transient and treble are finished. The first choice is the instrument's default.");
    g->AttachControl(at(IRECT(side, 226, right, 252), new Switch(kReload + pad, "reload every hit", true)), kPadReload + pad, group.c_str())
        ->SetTooltip("Every strike plays another take of this prompt, rendered ahead of time. The dots are the takes that are ready. "
                     "Switch it off to keep the last one you heard, or use < to step back through them.");
    g->AttachControl(at(IRECT(side, 256, right, 292), new Slider(kVariation + pad, "variation")), kNoTag, group.c_str())
        ->SetTooltip("How far reloaded takes stray. Zero is the same drum hit again, and 100% is a new take every time.");
    g->AttachControl(at(IRECT(right - 110, 592, right, 614), new Switch(kKeepTiming + pad, "keep timing", false)), kNoTag, group.c_str())
        ->SetTooltip("Hold the envelope while you transpose, instead of stretching it");
    if (pad == DRUMFORM_KICK)
      g->AttachControl(at(column(418 + 2 * 46, 40, 4, 3), new Slider(kPitchTarget, "tune to", true)), kTuneTo, group.c_str())
          ->SetTooltip("Aim the kick at a pitch. Use transpose instead to move a hit you already like.");
    if (pad == DRUMFORM_CYMBAL)
      g->AttachControl(at(column(418 + 2 * 46 - 2, 42, 4, 3), new Choice(param(pad, kTail), "tail")), kNoTag, group.c_str())
          ->SetTooltip("Fixed is two seconds. Natural rings out for up to six, and motion adds movement.");
  }
  g->AttachControl(new ITextControl(IRECT(left, PLUG_HEIGHT - 28, right, PLUG_HEIGHT - 8), "", Label(10.5f, TextFaint())), kNotes);

  // Last, so they cover the rest.
  ListPanel::Actions prompts;
  prompts.content = [this] {
    ListPanel::Content c;
    const std::string drum = drumform_instrument_name(selected_);
    c.rows = dice()[selected_];
    c.title = drum + " dice";
    c.help = "click a prompt to hear it.";
    c.empty = "no prompts for this drum yet";
    const auto current = std::find(c.rows.begin(), c.rows.end(), pads_[selected_].sound.prompt);
    c.marked = current == c.rows.end() ? -1 : static_cast<int>(current - c.rows.begin());
    c.removable = true;
    c.choice = diceName_.empty() ? "built-in list" : diceName_;
    c.entry = "type a prompt to add";
    c.name = "new list";
    c.action = "add current";
    return c;
  };
  const auto add = [this](const std::string& prompt) {
    editDice([&](DiceList& list) {
      auto& rows = list[selected_];
      if (!prompt.empty() && std::find(rows.begin(), rows.end(), prompt) == rows.end()) rows.push_back(prompt);
    });
  };
  prompts.pick = [this](int row) {
    const auto rows = dice()[selected_];
    if (row < static_cast<int>(rows.size())) setSound(rows[row], pads_[selected_].sound.seed);
  };
  prompts.remove = [this](int row) {
    const auto rows = dice()[selected_];
    if (row >= static_cast<int>(rows.size())) return;
    const auto prompt = rows[row];
    editDice([&](DiceList& list) { list[selected_].erase(std::remove(list[selected_].begin(), list[selected_].end(), prompt), list[selected_].end()); });
  };
  prompts.enter = add;
  prompts.act = [this, add] { add(pads_[selected_].sound.prompt); };
  prompts.menu = [this](IPopupMenu& menu) {
    menu.AddItem("built-in list", -1, diceName_.empty() ? IPopupMenu::Item::kChecked : IPopupMenu::Item::kNoFlags);
    for (const auto& name : diceNames(diceFolder()))
      menu.AddItem(name.c_str(), -1, name == diceName_ ? IPopupMenu::Item::kChecked : IPopupMenu::Item::kNoFlags);
    menu.AddSeparator();
    menu.AddItem("copy to a new list...");
    menu.AddItem("open the folder");
  };
  prompts.chosen = [this](int item) {
    const auto names = diceNames(diceFolder());
    const int count = static_cast<int>(names.size());
    if (item <= count) chooseDice(item ? names[item - 1] : "");
    else if (item == count + 3) openFolder(diceFolder());
    return item == count + 2;
  };
  prompts.named = [this](const std::string& typed) {
    try {
      const auto folder = diceFolder();
      const auto name = freeName(typed, diceNames(folder));
      writeDice(folder, name, dice());
      chooseDice(name);
    } catch (const std::exception& problem) {
      notice_ = problem.what();
      problem_ = true;
    }
  };
  g->AttachControl(new ListPanel(g->GetBounds(), prompts), kDicePanel)->Hide(true);

  ListPanel::Actions kits;
  kits.content = [this] {
    ListPanel::Content c;
    c.title = "kits";
    c.help = "a kit is a folder of six wavs. drumform studio can open each one.";
    c.rows = kitNames(outputFolder("Kits"));
    c.empty = "no kits yet. name this one to save it.";
    c.entry = "name these six pads to save them";
    c.action = "folder";
    return c;
  };
  kits.pick = [this, g](int row) {
    const auto names = kitNames(outputFolder("Kits"));
    if (row < static_cast<int>(names.size())) openFiles({outputFolder("Kits") + "/" + names[row]});
    g->GetControlWithTag(kKitPanel)->Hide(true);
  };
  kits.enter = [this](const std::string& name) { saveKitAs(name); };
  kits.act = [this] { openFolder(outputFolder("Kits")); };
  g->AttachControl(new ListPanel(g->GetBounds(), kits), kKitPanel)->Hide(true);
  g->AttachControl(new AboutPanel(g->GetBounds()), kAbout)->Hide(true);
  for (auto& hit : shown_) hit.reset();
  showPad();
}

void Drumform::selectPad(int pad) {
  if (pad == selected_) return;
  selected_ = pad;
  notice_.clear();
  showPad();
}

void Drumform::showPad() { // after a change to the selection, its seed or a restored state
  auto* g = GetUI();
  if (!g || !g->GetControlWithTag(kNotes)) return;
  const auto& pad = pads_[selected_];
  const auto show = [&](int tag, const std::string& text) {
    auto* field = static_cast<ui::TextField*>(g->GetControlWithTag(tag));
    field->SetStr(text.c_str());
    field->SetDirty(false);
  };
  show(kPrompt, pad.sound.prompt);
  show(kSeed, std::to_string(pad.sound.seed));
  auto* tune = static_cast<ui::MenuButton*>(g->GetControlWithTag(kFineTune));
  tune->SetLabel(pad.sound.fineTune.empty() ? "fine-tune" : pad.sound.fineTuneName.empty() ? "missing" : pad.sound.fineTuneName.c_str());
  tune->SetActive(!pad.sound.fineTune.empty());
  g->GetControlWithTag(kPrevious)->SetDisabled(pad.history.empty());
  for (int i = 0; i < PADS; i++)
    g->ForControlInGroup(("pad" + std::to_string(i)).c_str(), [&](IControl* control) { control->Hide(i != selected_); });
  shown_[selected_].reset();
  g->SetAllControlsDirty();
}

// Jumps to the drum that was hit, but never away from something that is being edited.
void Drumform::followHits(IGraphics& g, uint32_t played) {
  using namespace std::chrono;
  const auto now = steady_clock::now();
  if (!played || !GetParam(kFollow)->Bool() || now - chosen_ < seconds(2) || g.ControlIsCaptured() || g.IsInPlatformTextEntry()) return;
  float x = 0, y = 0;
  g.GetMouseLocation(x, y);
  if (g.GetMouseOver() >= 0 && y > 178) return; // below the pads, where a click changes the drum on show
  for (const int panel : {kDicePanel, kKitPanel, kAbout}) if (!g.GetControlWithTag(panel)->IsHidden()) return;
  // Of drums hit together, the first of these shows. Hats are last, as they play along with everything.
  static constexpr int order[] = {DRUMFORM_KICK, DRUMFORM_SNARE, DRUMFORM_CLAP, DRUMFORM_CYMBAL, DRUMFORM_PERC, DRUMFORM_HAT};
  for (const int pad : order) {
    if (pad == selected_) {
      if (played >> pad & 1) jumped_ = now;
      if (played >> pad & 1 || now - jumped_ < milliseconds(60)) return; // the rest came with it, a moment late
    } else if (played >> pad & 1) {
      selected_ = pad;
      jumped_ = now;
      showPad();
      return;
    }
  }
}

void Drumform::updateWindow(IGraphics& g) {
  const uint32_t played = played_.exchange(0);
  followHits(g, played);
  for (int i = 0; i < PADS; i++) {
    auto* pad = static_cast<PadControl*>(g.GetControlWithTag(kPadTags + i));
    pad->fade();
    if (played >> i & 1) pad->flash();
    pad->setLook(i == selected_, kit_.busy(i), !kit_.error(i).empty(), GetParam(kReload + i)->Bool(), GetParam(kOneDrum)->Bool());
    if (i == selected_) static_cast<Switch*>(g.GetControlWithTag(kPadReload + i))->setReady(kit_.fresh(i));
    const auto hit = kit_.hit(i);
    if (hit == shown_[i]) continue;
    shown_[i] = hit;
    pad->setHit(hit.get());
    if (i == selected_) static_cast<WaveControl*>(g.GetControlWithTag(kWave))->setHit(hit.get());
    if (hit)
      for (int c = 0; c < 11; c++)
        static_cast<ui::Slider*>(g.GetControlWithTag(kPadControls + i * kPadParams + kControls + c))->SetChosen(hit->controls[knobs[c]]);
    if (hit && i == DRUMFORM_KICK) static_cast<ui::Slider*>(g.GetControlWithTag(kTuneTo))->SetChosen(kit_.hz(i, hit->controls[DRUMFORM_PITCH]));
  }
  const auto& hit = shown_[selected_];
  if (!hit) static_cast<WaveControl*>(g.GetControlWithTag(kWave))->setHit(nullptr);
  g.GetControlWithTag(kSave)->SetDisabled(!hit);

  if (audition_ >= 0 && !kit_.busy(audition_)) {
    if (kit_.error(audition_).empty() && kit_.hit(audition_)) clicked_ |= 1u << audition_;
    audition_ = -1;
  }

  const auto state = kit_.state();
  const auto problem = kit_.error(selected_);
  std::string status;
  IColor color = COLOR_WHITE;
  const bool downloading = model_.empty() && download_.running();
  if (model_.empty()) {
    status = download_.message();
    if (!downloading && problem_ && !notice_.empty()) status = notice_, color = ui::Red();
    else if (status.empty()) status = "download the model (" + std::to_string(Download::size / 1000000) + " MB) or choose a drumform-v1 gguf to start", color = ui::Red();
    else if (download_.failed()) color = ui::Red();
  } else if (state == Kit::State::failed) status = kit_.message(), color = ui::Red();
  else if (!problem.empty()) status = problem, color = ui::Red();
  else if (state != Kit::State::ready) status = "loading drumform...";
  else if (!notice_.empty() && problem_) status = notice_, color = ui::Red();
  else if (kit_.busy()) status = "rendering on " + kit_.message();
  else if (!notice_.empty()) status = notice_, color = ui::Green();
  else if (hit) {
    char text[64];
    std::snprintf(text, sizeof(text), "ready. the last render took %.2f s on ", hit->seconds);
    status = text + kit_.message(), color = ui::Green();
  }
  setText(g, kStatus, status, color);
  auto* model = static_cast<ui::Button*>(g.GetControlWithTag(kModelButton));
  model->SetLabel(model_.empty() ? "choose model" : plug::utf8(model_.stem()).c_str());
  const auto show = [&](int tag, bool visible) {
    auto* control = g.GetControlWithTag(tag);
    if (control->IsHidden() == visible) control->Hide(!visible);
    return control;
  };
  show(kDeviceChoice, !model_.empty());
  auto* download = static_cast<ui::Button*>(show(kDownload, model_.empty()));
  download->SetLabel(downloading ? "cancel" : "download model");
  download->SetActive(!downloading);
  static_cast<ProgressLine*>(show(kProgress, downloading))->setProgress(download_.progress());

#if defined(__APPLE__)
  constexpr const char* devices = "audio and midi devices are in Drumform > Settings.";
#else
  constexpr const char* devices = "audio and midi devices are in File > Preferences.";
#endif
  std::string notes;
  if (hit && *hit->limited) notes = std::string("reached a limit: ") + hit->limited;
  else if (hit && *hit->notes) notes = hit->notes;
  else notes = hostedPlugin ? GetParam(kOneDrum)->Bool() ? "every note plays the selected drum."
                             : "play the pads from a midi track. on a drum rack pad, switch on one drum." : devices;
  {
    const auto& sound = pads_[selected_].sound;
    std::string extra;
    const auto add = [&](const std::string& text) { extra += (extra.empty() ? "" : ", ") + text; };
    if (sound.styleSeed >= 0) add("style seed " + std::to_string(sound.styleSeed));
    if (sound.pinned) add("pinned targets");
    if (!sound.dips) add("no cymbal filter");
    if (!extra.empty()) notes = "from the preset: " + extra + ". all auto clears this.";
    if (selected_ == DRUMFORM_KICK && GetParam(kPitchTarget)->Value() > noTarget + .5 && !request(selected_).settings.hz)
      notes = "tune to waits while transpose or pitch is set. double-click those to use it.";
  }
  for (size_t at = 0; (at = notes.find('\n', at)) != std::string::npos; at += 2) // notes are sentences, some without a period
    notes.replace(at, 1, at && notes[at - 1] == '.' ? " " : ". ");
  setText(g, kNotes, notes, ui::TextFaint());
}

void Drumform::OnUIOpen() {
  opening_ = {};
  Plugin::OnUIOpen();
  publish();
  configureKit();
  kit_.activate();
}

void Drumform::OnIdle() {
  followTakes();
  publish(); // automation moves the parameters without touching the window
  if (const auto now = std::chrono::steady_clock::now(); model_.empty() && now - looked_ > std::chrono::milliseconds(500)) {
    looked_ = now;
    findModel(); // this window's download, another's, or a file that someone put there
  }
  if (!model_.empty()) download_.stop();
  configureKit();
  if (auto* g = GetUI(); g && g->GetControlWithTag(kNotes)) updateWindow(*g);
}

// ---- audio ----

void Drumform::OnReset() {
  midi_.Clear();
  midi_.Resize(GetBlockSize());
  for (auto& voice : voices_) voice.sample.reset();
  kit_.setRate(GetSampleRate());
  publish();
  configureKit();
  kit_.activate();
}

void Drumform::ProcessMidiMsg(const IMidiMsg& msg) { midi_.Add(msg); }

void Drumform::strike(int pad, float velocity, int offset) {
  played_ |= 1u << pad;
  const auto take = kit_.strike(takes_, pad);
  if (!take) return;
  const float release = 1.f / static_cast<float>(.006 * GetSampleRate());
  Voice* free = nullptr;
  for (auto& voice : voices_) {
    if (voice.sample && voice.pad == pad && !voice.fadeStep) voice.fadeStep = release; // a pad plays one hit at a time
    if (!voice.sample && !free) free = &voice;
  }
  if (!free) free = &*std::max_element(voices_.begin(), voices_.end(), [](const Voice& a, const Voice& b) { return a.position < b.position; });
  *free = {take, pad, 0, offset, velocity, 1.f, 0.f};
}

void Drumform::ProcessBlock(sample**, sample** outputs, int frames) {
  // A bounce runs faster than the network, so wait for it there when there is something to play.
  // The host may also be too busy to run the timer that follows automation.
  if (GetRenderingOffline()) publish();
  const bool wait = GetRenderingOffline() && !midi_.Empty() && midi_.Peek().mOffset < frames;
  for (int waited = 0; wait && (kit_.busy() || kit_.refilling()) && waited < 30000; waited++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  kit_.collect(takes_);
  for (int c = 0; c < NOutChansConnected(); c++) std::fill_n(outputs[c], frames, 0.);
  const uint32_t clicked = clicked_.exchange(0);
  for (int pad = 0; pad < PADS; pad++) if (clicked >> pad & 1) strike(pad, .8f, 0);
  for (; !midi_.Empty() && midi_.Peek().mOffset < frames; midi_.Remove()) {
    const auto& msg = midi_.Peek();
    if (msg.StatusMsg() != IMidiMsg::kNoteOn || !msg.Velocity()) continue;
    const int pad = GetParam(kOneDrum)->Bool() ? selected_.load() : padForNote(msg.NoteNumber());
    const float velocity = msg.Velocity() / 127.f;
    if (pad >= 0) strike(pad, velocity * velocity, std::max(0, msg.mOffset));
  }
  midi_.Flush(frames);
  std::array<float, PADS> level;
  for (int pad = 0; pad < PADS; pad++) level[pad] = static_cast<float>(DBToAmp(GetParam(param(pad, kLevel))->Value()));
  const int channels = std::min(2, NOutChansConnected());
  for (auto& voice : voices_) {
    if (!voice.sample) continue;
    const auto& audio = voice.sample->audio;
    const float gain = voice.gain * level[voice.pad];
    int i = std::min(voice.delay, frames);
    voice.delay -= i;
    for (; i < frames && voice.position < audio[0].size() && voice.fade > 0; i++, voice.position++) {
      for (int c = 0; c < channels; c++) outputs[c][i] += gain * voice.fade * audio[c][voice.position];
      voice.fade -= voice.fadeStep;
    }
    if (voice.position >= audio[0].size() || voice.fade <= 0) voice.sample.reset(); // the kit still holds it
  }
  if (!hostedPlugin)
    for (int c = 0; c < channels; c++) for (int i = 0; i < frames; i++) outputs[c][i] = std::clamp<sample>(outputs[c][i], -1., 1.);
}

// ---- state ----

// Version 1 had only a prompt and seed for each pad, and the parameters before kReload. Version 2 had no fine-tunes.
bool Drumform::SerializeState(IByteChunk& chunk) const {
  std::lock_guard<std::mutex> lock(padsMutex_);
  const int count = kParams;
  chunk.Put(&stateVersion);
  const int selected = selected_;
  chunk.Put(&selected);
  for (const auto& p : pads_) {
    const auto& s = p.sound;
    chunk.PutStr(s.prompt.c_str());
    chunk.Put(&s.seed);
    const int pad = static_cast<int>(&p - pads_.data());
    const int flags = s.frozen | GetParam(kKeepTiming + pad)->Bool() << 1 | s.dips << 2 | s.pinned << 3;
    chunk.Put(&flags);
    chunk.Put(&s.base);
    chunk.Put(&s.styleSeed);
    const double target = pad == DRUMFORM_KICK && GetParam(kPitchTarget)->Value() > noTarget + .5 ? GetParam(kPitchTarget)->Value() : 0;
    chunk.Put(&target);
    chunk.Put(&s.pinTimes);
    chunk.Put(&s.pinLevels);
    chunk.PutStr(s.fineTune.c_str());
    chunk.PutStr(s.fineTuneName.c_str());
  }
  chunk.Put(&count);
  return SerializeParams(chunk);
}

int Drumform::UnserializeState(const IByteChunk& chunk, int startPos) {
  int version = 0, selected = 0, count = kReload;
  int position = chunk.Get(&version, startPos);
  if (position < 0 || version < 1 || version > stateVersion) return -1;
  const auto get = [&](auto& value) { if (position >= 0) position = chunk.Get(&value, position); };
  get(selected);
  std::array<Pad, PADS> pads;
  std::array<double, kParams> missing; // for states from before a parameter
  for (int id = 0; id < kParams; id++) missing[id] = GetParam(id)->GetDefault();
  for (auto& pad : pads) {
    auto& s = pad.sound;
    WDL_String text;
    if (position >= 0) position = chunk.GetStr(text, position);
    s.prompt = text.Get();
    get(s.seed);
    if (version < 2) continue;
    int flags = 4;
    get(flags);
    s.frozen = flags & 1, s.dips = flags & 4, s.pinned = flags & 8;
    missing[kKeepTiming + (&pad - pads.data())] = (flags & 2) != 0;
    get(s.base);
    get(s.styleSeed);
    double target = 0;
    get(target);
    if (target > 0) missing[kPitchTarget] = target;
    get(s.pinTimes);
    get(s.pinLevels);
    if (version < 3) continue;
    for (auto* field : {&s.fineTune, &s.fineTuneName}) {
      if (position >= 0) position = chunk.GetStr(text, position);
      *field = text.Get();
    }
  }
  if (version > 1) get(count);
  if (position < 0 || count < 0 || count > kParams) return -1;
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    pads_ = std::move(pads);
  }
  findFineTunes();
  selected_ = std::clamp(selected, 0, PADS - 1);
  for (int id = 0; id < kParams; id++) {
    double value = missing[id];
    if (id < count) get(value);
    if (position >= 0) GetParam(id)->Set(value);
  }
  OnParamReset(kPresetRecall);
  return position;
}

void Drumform::OnRestoreState() {
  Plugin::OnRestoreState();
  publish();
  showPad();
}
