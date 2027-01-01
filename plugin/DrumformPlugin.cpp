#include "DrumformPlugin.h"
#include "IPlug_include_in_plug_src.h"
#include "IControls.h"
#include "Controls.h"
#include "Ideas.h"
#include "Platform.h"

#include <chrono>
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
constexpr int stateVersion = 1;
enum Tags { kStatus = 1, kModelButton, kPrompt, kPrevious, kSeed, kDice, kWave, kSave, kNotes, kAbout, kPadTags, kPadControls = kPadTags + PADS };

constexpr const char* padNotes[PADS] = {"C1", "D1", "D#1", "F#1", "C#2", "A1"}; // with middle C as C3
constexpr int knobs[11] = {DRUMFORM_ATTACK, DRUMFORM_BODY, DRUMFORM_DECAY, DRUMFORM_BASS, DRUMFORM_LOW_MID, DRUMFORM_UPPER_MID,
                           DRUMFORM_AIR, DRUMFORM_RING, DRUMFORM_PITCH, DRUMFORM_RESONANCE, DRUMFORM_CREST};
const std::initializer_list<const char*> detailNames[PADS] = {
  {"Micro", "Plain", "Needle"}, {"Needle", "Plain", "Micro"}, {"Needle", "Plain", "Micro"},
  {"Bridge", "Filament", "Lens", "Plain"}, {"Filament", "Bridge", "Lens", "Plain"}, {"Needle", "Plain"}};
constexpr double automatic = -3.1; // below the controls' range of -3 to 3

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

// A pad: click to play and select it.
class PadControl : public IControl {
public:
  PadControl(int pad, std::function<void(int)> strike) : IControl(IRECT()), pad_(pad), strike_(std::move(strike)) {}
  void setHit(const drumform_hit* hit) { peaks_ = hit ? outline(*hit, 40) : std::vector<float>{}; SetDirty(false); }
  void setLook(bool selected, bool busy, bool failed) {
    if (selected == selected_ && busy == busy_ && failed == failed_) return;
    selected_ = selected, busy_ = busy, failed_ = failed;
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
    g.DrawText(ui::Label(13.f, COLOR_WHITE), drumform_instrument_name(pad_), top);
    g.DrawText(ui::Label(10.f, ui::TextFaint(), EAlign::Far), padNotes[pad_], top);
    drawOutline(g, inner.GetReducedFromTop(26.f), peaks_, busy_ ? ui::TextFaint() : selected_ ? ui::Red() : ui::TextDim());
    if (peaks_.empty() || failed_)
      g.DrawText(ui::Label(11.f, failed_ ? ui::Red() : ui::TextFaint(), EAlign::Center), failed_ ? "failed" : busy_ ? "waiting" : "", inner.GetReducedFromTop(26.f));
  }
  void OnMouseDown(float, float, const IMouseMod& mod) override { if (mod.L) strike_(pad_); }

private:
  int pad_;
  std::function<void(int)> strike_;
  std::vector<float> peaks_;
  bool selected_ = false, busy_ = false, failed_ = false;
  float flash_ = 0;
};

// The selected hit. Click to hear it, drag to take the WAV to a track or folder.
class WaveControl : public IControl {
public:
  WaveControl(std::function<void()> play, std::function<std::string()> file)
      : IControl(IRECT()), play_(std::move(play)), file_(std::move(file)) {}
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
    pads_[pad].prompt = r.prompt;
    pads_[pad].seed = r.seed;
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
  }
  findModel();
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
    q.prompt = pads_[pad].prompt;
    r.seed = pads_[pad].seed;
  }
  r.amount = value(kAmount) / 100;
  r.suggest = value(kSuggest) / 100;
  r.width = value(kWidth) < .3 ? 0 : value(kWidth) / 100;
  r.semitones = value(kTranspose);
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
  return q;
}

void Drumform::publish() {
  for (int pad = 0; pad < PADS; pad++) kit_.set(pad, request(pad));
}

void Drumform::setSound(std::string prompt, uint32_t seed) {
  auto& pad = pads_[selected_];
  audition_ = selected_;
  notice_.clear();
  if (prompt == pad.prompt && seed == pad.seed) return;
  pad.history.emplace_back(pad.prompt, pad.seed);
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    pad.prompt = std::move(prompt);
    pad.seed = seed;
  }
  showPad();
}

static std::mt19937& random() {
  static std::mt19937 generator(std::random_device{}());
  return generator;
}

// Every idea for this pad comes up once before any repeats. The seed stays, so the prompt is the only change.
void Drumform::rollPrompt() {
  auto& pad = pads_[selected_];
  const auto& list = ideas(selected_);
  for (;;) {
    if (pad.deck.empty()) {
      for (int i = 0; i < static_cast<int>(list.size()); i++) pad.deck.push_back(i);
      std::shuffle(pad.deck.begin(), pad.deck.end(), random());
    }
    const std::string prompt = list[pad.deck.back()];
    pad.deck.pop_back();
    if (prompt == pad.prompt) continue;
    setSound(prompt, pad.seed);
    return;
  }
}
void Drumform::rollSeed() {
  setSound(pads_[selected_].prompt, std::uniform_int_distribution<uint32_t>(0, 9999999)(random()));
}
void Drumform::previousSound() {
  auto& pad = pads_[selected_];
  if (pad.history.empty()) return;
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    std::tie(pad.prompt, pad.seed) = pad.history.back();
  }
  pad.history.pop_back();
  audition_ = selected_;
  showPad();
}
void Drumform::resetControls() {
  for (int i = 0; i < 11; i++) {
    const int id = param(selected_, kControls + i);
    BeginInformHostOfParamChangeFromUI(id);
    SendParameterValueFromUI(id, GetParam(id)->GetDefault(true));
    EndInformHostOfParamChangeFromUI(id);
    if (auto* g = GetUI()) g->ForControlWithParam(id, [&](IControl* c) { c->SetValueFromDelegate(GetParam(id)->GetDefault(true)); });
  }
}

// ---- the model file ----

void Drumform::findModel() {
  try {
    model_ = plug::environmentPath("DRUMFORM_MODEL");
    if (model_.empty()) {
      std::ifstream pointer(modelPointer());
      std::string line;
      if (std::getline(pointer, line)) model_ = fs::u8path(line);
    }
    std::vector<fs::path> folders = {plug::applicationDataDirectory(PLUG_NAME) / "models", plug::moduleDirectory()};
    if (const std::string development = DRUMFORM_DEV_MODELS; !development.empty()) folders.push_back(fs::u8path(development));
    std::error_code error;
    for (const auto& folder : folders)
      for (const char* type : {"f16", "f32", "q8_0"}) {
        const auto file = folder / ("drumform-v1-" + std::string(type) + ".gguf");
        if (!fs::is_regular_file(model_, error) && fs::is_regular_file(file, error)) model_ = file;
      }
    if (!fs::is_regular_file(model_, error)) model_.clear();
  } catch (const std::exception& error) {
    notice_ = error.what();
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

std::string Drumform::outputFolder() const { return plug::utf8(plug::musicDirectory() / PLUG_NAME); }

std::string Drumform::savedFile(int index) {
  auto& pad = pads_[index];
  const auto hit = kit_.hit(index);
  if (!hit) return {};
  std::error_code error;
  if (pad.saved == hit && fs::is_regular_file(fs::u8path(pad.savedPath), error)) return pad.savedPath;
  try {
    pad.savedPath = saveHit(outputFolder(), request(index), *hit);
    pad.saved = hit;
    notice_ = "saved " + plug::utf8(fs::u8path(pad.savedPath).filename());
    return pad.savedPath;
  } catch (const std::exception& problem) {
    notice_ = problem.what();
    return {};
  }
}

void Drumform::openOutputFolder() {
  try {
    fs::create_directories(fs::u8path(outputFolder()));
    WDL_String path(outputFolder().c_str());
    GetUI()->RevealPathInExplorerOrFinder(path);
  } catch (const std::exception& problem) {
    notice_ = problem.what();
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
  g->AttachControl(new ITextControl(IRECT(left, 14, left + 96, 44), "drumform", Label(21.f, COLOR_WHITE)));
  g->AttachControl(at(IRECT(left + 104, 19, left + 162, 43), new Button([g](IControl*) { g->GetControlWithTag(kAbout)->Hide(false); }, "about", Button::Icon::none, 11.f)))
      ->SetTooltip("Who made Drumform");
  g->AttachControl(at(IRECT(right - 300, 17, right - 150, 43), new Button([this](IControl*) { chooseModel(); }, "model...", Button::Icon::none, 11.f)), kModelButton);
  g->AttachControl(at(IRECT(right - 138, 17 - labelPitch, right, 43), new Choice(kDevice, "")))
      ->SetTooltip("A hit takes well under a second on a recent GPU, and several seconds on the CPU");
  g->AttachControl(new ITextControl(IRECT(left, 47, right, 67), "", Label(12.f, COLOR_WHITE)), kStatus);

  for (int pad = 0; pad < PADS; pad++)
    g->AttachControl(at(column(76, 96, PADS, pad), new PadControl(pad, [this](int p) { selectPad(p); clicked_ |= 1u << p; })), kPadTags + pad);

  // The selected pad.
  g->AttachControl(at(IRECT(left, 184, right - 264, 216), new TextField("", "describe the sound, or leave it to the seed", 240,
                                                                        [this](const char* text) { setSound(text, pads_[selected_].seed); })), kPrompt)
      ->SetTooltip("Materials, rooms, genres, machines, moods. Press enter to hear it.");
  g->AttachControl(at(IRECT(right - 256, 184, right - 224, 216), new Button([this](IControl*) { rollPrompt(); }, "", Button::Icon::dice)), kDice)
      ->SetTooltip("A prompt idea for this drum. The seed stays the same.");
  g->AttachControl(at(IRECT(right - 212, 184, right - 180, 216), new Button([this](IControl*) { previousSound(); }, "<")), kPrevious)
      ->SetTooltip("Back to the previous prompt and seed");
  g->AttachControl(at(IRECT(right - 172, 184, right - 88, 216), new TextField("", "seed", 10, [this](const char* text) {
    char* end = nullptr;
    const unsigned long long seed = std::strtoull(text, &end, 10);
    if (*text >= '0' && *text <= '9' && !*end && seed <= 2147483647ull) setSound(pads_[selected_].prompt, static_cast<uint32_t>(seed));
    else showPad();
  })), kSeed)->SetTooltip("The same seed, prompt and controls give the same hit");
  g->AttachControl(at(IRECT(right - 80, 184, right, 216), new Button([this](IControl*) { rollSeed(); }, "new take", Button::Icon::none, 11.f)))
      ->SetTooltip("Another hit from the same prompt, with a new seed");

  const float side = right - 178;
  g->AttachControl(at(IRECT(left, 226, side - 12, 322), new WaveControl([this] { clicked_ |= 1u << selected_; }, [this] { return savedFile(selected_); })), kWave);
  g->AttachControl(at(IRECT(side, 292, side + 84, 322), new Button([this](IControl*) { savedFile(selected_); }, "save wav", Button::Icon::none, 11.f)), kSave)
      ->SetTooltip("Save this hit in Music/Drumform. Drumform Studio can open the file and recall its settings.");
  g->AttachControl(at(IRECT(side + 92, 292, right, 322), new Button([this](IControl*) { openOutputFolder(); }, "folder", Button::Icon::none, 11.f)));

  const auto heading = [&](float top, const char* title, const char* help) {
    g->AttachControl(new IPanelControl(IRECT(left, top, right, top + 1), FrameSoft()));
    g->AttachControl(new ITextControl(IRECT(left, top + 7, left + 84, top + 29), title, Label(14.f, COLOR_WHITE)));
    g->AttachControl(new ITextControl(IRECT(left + 86, top + 7, right - 130, top + 29), help, Label(10.5f)));
  };
  heading(379, "controls", "auto follows the prompt and seed. drag to hold a value, double-click to let go.");
  heading(585, "finish", "edits to the finished hit, without running the network again.");
  g->AttachControl(at(IRECT(right - 110, 386, right, 408), new Button([this](IControl*) { resetControls(); }, "all auto", Button::Icon::none, 11.f)));
  struct Row { int which; const char* label; const char* tip; };
  static constexpr Row first[] = {
    {kAmount, "prompt strength", "How strongly the prompt colors the sound"},
    {kSuggest, "prompt reach", "How far the prompt moves the controls that are on auto"},
    {kWidth, "width", "Stereo width. Zero is mono."},
    {kTranspose, "transpose", "Play the hit higher or lower"}};
  static constexpr Row controls[] = {
    {kControls, "attack", "Time to the peak"}, {kControls + 1, "body", "How long the main part lasts"},
    {kControls + 2, "decay", "How long the tail lasts"}, {kControls + 3, "bass", "Energy at the bottom"},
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
    add(first, 4, 332, false);
    add(controls, 11, 418, true);
    add(finish, 8, 622, false);
    g->AttachControl(at(IRECT(side, 221, right, 264), new Choice(param(pad, kDetail), "detail")), kNoTag, group.c_str())
        ->SetTooltip("How the transient and treble are finished. The first choice is the instrument's default.");
    if (pad == DRUMFORM_CYMBAL)
      g->AttachControl(at(column(418 + 2 * 46 - 2, 42, 4, 3), new Choice(param(pad, kTail), "tail")), kNoTag, group.c_str())
          ->SetTooltip("Fixed is two seconds. Natural rings out for up to six, and motion adds movement.");
  }
  g->AttachControl(new ITextControl(IRECT(left, PLUG_HEIGHT - 28, right, PLUG_HEIGHT - 8), "", Label(10.5f, TextFaint())), kNotes);
  g->AttachControl(new AboutPanel(g->GetBounds()), kAbout)->Hide(true); // last, so it covers the rest
  for (auto& hit : shown_) hit.reset();
  showPad();
}

void Drumform::selectPad(int pad) {
  if (pad == selected_) return;
  selected_ = pad;
  kit_.select(pad);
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
  show(kPrompt, pad.prompt);
  show(kSeed, std::to_string(pad.seed));
  g->GetControlWithTag(kPrevious)->SetDisabled(pad.history.empty());
  for (int i = 0; i < PADS; i++)
    g->ForControlInGroup(("pad" + std::to_string(i)).c_str(), [&](IControl* control) { control->Hide(i != selected_); });
  shown_[selected_].reset();
  g->SetAllControlsDirty();
}

void Drumform::updateWindow(IGraphics& g) {
  const uint32_t played = played_.exchange(0);
  for (int i = 0; i < PADS; i++) {
    auto* pad = static_cast<PadControl*>(g.GetControlWithTag(kPadTags + i));
    pad->fade();
    if (played >> i & 1) pad->flash();
    pad->setLook(i == selected_, kit_.busy(i), !kit_.error(i).empty());
    const auto hit = kit_.hit(i);
    if (hit == shown_[i]) continue;
    shown_[i] = hit;
    pad->setHit(hit.get());
    if (i == selected_) static_cast<WaveControl*>(g.GetControlWithTag(kWave))->setHit(hit.get());
    if (hit)
      for (int c = 0; c < 11; c++)
        static_cast<ui::Slider*>(g.GetControlWithTag(kPadControls + i * kPadParams + kControls + c))->SetChosen(hit->proposed[knobs[c]]);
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
  if (model_.empty()) status = "choose a drumform-v1 gguf model to start", color = ui::Red();
  else if (state == Kit::State::failed) status = kit_.message(), color = ui::Red();
  else if (!problem.empty()) status = problem, color = ui::Red();
  else if (state != Kit::State::ready) status = "loading drumform...";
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
  model->SetActive(model_.empty());

  std::string notes;
  if (hit && *hit->limited) notes = std::string("reached a limit: ") + hit->limited;
  else if (hit && *hit->notes) notes = hit->notes;
  else notes = hostedPlugin ? "play the pads from a midi track. they follow the general midi drum map." : "audio and midi devices are in File > Preferences.";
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
  publish(); // automation moves the parameters without touching the window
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
  if (!samples_[pad]) return;
  const float release = 1.f / static_cast<float>(.006 * GetSampleRate());
  Voice* free = nullptr;
  for (auto& voice : voices_) {
    if (voice.sample && voice.pad == pad && !voice.fadeStep) voice.fadeStep = release; // a pad plays one hit at a time
    if (!voice.sample && !free) free = &voice;
  }
  if (!free) free = &*std::max_element(voices_.begin(), voices_.end(), [](const Voice& a, const Voice& b) { return a.position < b.position; });
  *free = {samples_[pad], pad, 0, offset, velocity, 1.f, 0.f};
}

void Drumform::ProcessBlock(sample**, sample** outputs, int frames) {
  // A bounce runs faster than the network, so wait for it there.
  // The host may also be too busy to run the timer that follows automation.
  if (GetRenderingOffline()) publish();
  for (int waited = 0; GetRenderingOffline() && kit_.busy() && waited < 30000; waited++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  kit_.collect(samples_);
  for (int c = 0; c < NOutChansConnected(); c++) std::fill_n(outputs[c], frames, 0.);
  const uint32_t clicked = clicked_.exchange(0);
  for (int pad = 0; pad < PADS; pad++) if (clicked >> pad & 1) strike(pad, .8f, 0);
  for (; !midi_.Empty() && midi_.Peek().mOffset < frames; midi_.Remove()) {
    const auto& msg = midi_.Peek();
    if (msg.StatusMsg() != IMidiMsg::kNoteOn || !msg.Velocity()) continue;
    const int pad = padForNote(msg.NoteNumber());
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

bool Drumform::SerializeState(IByteChunk& chunk) const {
  std::lock_guard<std::mutex> lock(padsMutex_);
  chunk.Put(&stateVersion);
  chunk.Put(&selected_);
  for (const auto& pad : pads_) {
    chunk.PutStr(pad.prompt.c_str());
    chunk.Put(&pad.seed);
  }
  return SerializeParams(chunk);
}

int Drumform::UnserializeState(const IByteChunk& chunk, int startPos) {
  int version = 0, selected = 0;
  int position = chunk.Get(&version, startPos);
  if (position < 0 || version != stateVersion) return -1;
  position = chunk.Get(&selected, position);
  std::array<Pad, PADS> pads;
  for (auto& pad : pads) {
    WDL_String text;
    if (position >= 0) position = chunk.GetStr(text, position);
    if (position >= 0) position = chunk.Get(&pad.seed, position);
    if (position < 0) return position;
    pad.prompt = text.Get();
    pad.history.clear();
  }
  {
    std::lock_guard<std::mutex> lock(padsMutex_);
    pads_ = std::move(pads);
  }
  selected_ = std::clamp(selected, 0, PADS - 1);
  kit_.select(selected_);
  return UnserializeParams(chunk, position);
}

void Drumform::OnRestoreState() {
  Plugin::OnRestoreState();
  publish();
  showPad();
}
