#pragma once
#include "IPlug_include_in_plug_hdr.h"
#include "Download.h"
#include "Files.h"

#include <chrono>
#include <filesystem>

// Each pad has these, in the order of the window.
enum PadParam {
  kAmount, kSuggest, kWidth, kTranspose,
  kControls, // the generator's eleven, without width
  kDetail = kControls + 11, kTail,
  kTiming, kLevel = kTiming + 3, kTone, kPadParams = kTone + 4
};
enum Params { kDevice, kPads, kReload = kPads + PADS * kPadParams, kVariation = kReload + PADS, kOneDrum = kVariation + PADS, kFollow, kKeepTiming, kPitchTarget = kKeepTiming + PADS, kParams };

namespace iplug::igraphics { class IPopupMenu; }

// Six drum pads that run Drumform in their own process.
class Drumform final : public iplug::Plugin {
public:
  explicit Drumform(const iplug::InstanceInfo& info);
  void ProcessBlock(iplug::sample** inputs, iplug::sample** outputs, int frames) override;
  void ProcessMidiMsg(const iplug::IMidiMsg& msg) override;
  void OnReset() override;
  void OnIdle() override;
  void OnUIOpen() override;
  bool SerializeState(iplug::IByteChunk& chunk) const override;
  int UnserializeState(const iplug::IByteChunk& chunk, int startPos) override;
  void OnRestoreState() override;

private:
  static int param(int pad, int which) { return kPads + pad * kPadParams + which; }
  void layout(iplug::igraphics::IGraphics& graphics);
  void showPad();
  void updateWindow(iplug::igraphics::IGraphics& graphics);
  void followHits(iplug::igraphics::IGraphics& graphics, uint32_t played); // shows the drum that was hit

  // What a pad plays, apart from its parameters.
  struct Sound {
    std::string prompt;
    uint32_t seed = 0;
    // The rest comes from presets and from takes of a reloading pad. Only the fine-tune has a control in the window.
    bool frozen = false;
    std::array<float, DRUMFORM_CONTROLS> base{};
    int64_t styleSeed = -1;
    std::string fineTune, fineTuneName; // its id, or empty
    AdapterPtr adapter; // null while the fine-tune is not on this computer
    bool dips = true, pinned = false;
    std::array<double, 3> pinTimes{};
    std::array<double, 4> pinLevels{};
  };
  struct Past {
    Sound sound;
    std::vector<double> params; // only when the next sound changed them
  };

  PadRequest request(int pad) const;
  void publish();
  void followTakes();
  void remember(int pad, bool params);
  void setParam(int id, double value);
  double moveTime(int pad, int which, double value, bool start); // attack, body and decay push each other
  void selectPad(int pad);
  void setSound(std::string prompt, uint32_t seed); // for the selected pad, and plays it once rendered
  void rollPrompt();
  void rollSeed();
  void previousSound();
  void resetControls();
  void holdControls(); // where the hit on show has them

  void load(const PadPreset& preset);
  void openFiles(const std::vector<std::string>& paths); // presets, tagged WAVs or kit folders
  void chooseFile();
  void saveKitAs(const std::string& name);
  PadPreset preset(int pad) const;

  void useFineTune(int pad, const FineTune& tune); // or none, without an adapter
  void findFineTunes();                            // that were missing
  void fineTuneMenu(iplug::igraphics::IPopupMenu& menu);
  void chooseFineTune(int item);

  DiceList dice(); // the chosen list, as it is on disk now
  void chooseDice(const std::string& name);
  void editDice(const std::function<void(DiceList&)>& edit);

  void findModel();
  void downloadModel(); // or stops it
  void configureKit();
  void chooseModel();

  std::string outputFolder(const char* inside = nullptr) const;
  std::string savedFile(int pad); // writes the hit once
  void openFolder(const std::string& folder);

  struct Pad {
    Sound sound;
    std::vector<Past> history;              // for the back button
    std::vector<std::string> deck, deckFrom; // prompts the dice has left, and the list they came from
    HitPtr saved;
    std::string savedPath;
  };
  std::array<Pad, PADS> pads_;
  mutable std::mutex padsMutex_; // prompts and seeds: an offline render reads them on the audio thread
  std::array<HitPtr, PADS> shown_;
  std::atomic<int> selected_{0};
  std::unique_lock<std::recursive_timed_mutex> opening_;
  std::array<double, 3> grabbed_{}; // the times when a drag of one started
  std::chrono::steady_clock::time_point chosen_, jumped_; // when a pad was last clicked, and the last jump to one
  int audition_ = -1; // a pad to play when its render is done
  std::filesystem::path model_;
  std::chrono::steady_clock::time_point looked_; // for a model, last
  std::string notice_;
  bool problem_ = false; // the notice is about something that failed
  std::string diceName_; // empty for the built-in list
  std::vector<FineTune> listed_; // in the open menu
  Kit kit_;
  Download download_;

  // Notes from the window, as a bit per pad. Hosts send theirs through ProcessMidiMsg.
  std::atomic<uint32_t> clicked_{0};
  std::atomic<uint32_t> played_{0}; // for the pads' flash

  // Audio thread.
  struct Voice {
    SamplePtr sample;
    int pad = 0;
    size_t position = 0;
    int delay = 0;
    float gain = 0, fade = 1, fadeStep = 0;
  };
  void strike(int pad, float velocity, int offset);
  Takes takes_;
  std::array<Voice, 24> voices_;
  iplug::IMidiQueue midi_;
};
