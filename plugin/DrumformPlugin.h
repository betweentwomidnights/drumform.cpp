#pragma once
#include "IPlug_include_in_plug_hdr.h"
#include "Kit.h"

#include <filesystem>

// Each pad has these, in the order of the window.
enum PadParam {
  kAmount, kSuggest, kWidth, kTranspose,
  kControls, // the generator's eleven, without width
  kDetail = kControls + 11, kTail,
  kTiming, kLevel = kTiming + 3, kTone, kPadParams = kTone + 4
};
enum Params { kDevice, kPads, kParams = kPads + PADS * kPadParams };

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

  PadRequest request(int pad) const;
  void publish();
  void selectPad(int pad);
  void setSound(std::string prompt, uint32_t seed); // for the selected pad, and plays it once rendered
  void rollPrompt();
  void rollSeed();
  void previousSound();
  void resetControls();

  void findModel();
  void configureKit();
  void chooseModel();

  std::string outputFolder() const;
  std::string savedFile(int pad); // writes the hit once
  void openOutputFolder();

  struct Pad {
    std::string prompt;
    uint32_t seed = 0;
    std::vector<std::pair<std::string, uint32_t>> history; // for the back button
    std::vector<int> deck; // ideas the dice has left
    HitPtr saved;
    std::string savedPath;
  };
  std::array<Pad, PADS> pads_;
  mutable std::mutex padsMutex_; // prompts and seeds: an offline render reads them on the audio thread
  std::array<HitPtr, PADS> shown_;
  int selected_ = 0;
  std::unique_lock<std::recursive_timed_mutex> opening_;
  int audition_ = -1; // a pad to play when its render is done
  std::filesystem::path model_;
  std::string notice_;
  Kit kit_;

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
  std::array<SamplePtr, PADS> samples_;
  std::array<Voice, 24> voices_;
  iplug::IMidiQueue midi_;
};
