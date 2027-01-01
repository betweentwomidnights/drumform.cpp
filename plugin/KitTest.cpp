// KitTest.cpp: the plug-in's worker without a host.
//   drumform-kit-test <model.gguf> [cpu]
//   drumform-kit-test <model.gguf> ideas    renders every prompt the dice can roll
#include "Ideas.h"
#include "Kit.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <set>

static int failures = 0;
static void expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  failures += !ok;
}
static double wait(const Kit& kit) {
  const auto start = std::chrono::steady_clock::now();
  const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
  while ((kit.busy() || kit.state() == Kit::State::idle || kit.state() == Kit::State::loading) && elapsed() < 120) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  return elapsed();
}

static int renderIdeas(const char* model) {
  char error[512] = "";
  auto* engine = drumform_open(model, "", 0, error, sizeof(error));
  if (!engine) return std::printf("FAIL %s\n", error), 2;
  for (int pad = 0; pad < PADS; pad++) {
    std::set<std::string> seen;
    for (const char* prompt : ideas(pad)) {
      drumform_request r;
      drumform_defaults(&r, pad);
      r.prompt = prompt;
      auto* hit = drumform_render(engine, &r, nullptr, nullptr, error, sizeof(error));
      const std::string notes = hit ? hit->notes : error;
      const bool ok = hit && seen.insert(prompt).second && notes.find("No support") == std::string::npos && notes.find("No text") == std::string::npos;
      failures += !ok;
      // Words in brackets go to the sentence encoder instead of the vocabulary.
      std::printf("%s %-7s %-44s [%s] %s\n", ok ? "ok  " : "FAIL", drumform_instrument_name(pad), prompt, hit ? hit->unmatched : "", ok ? "" : notes.c_str());
      drumform_hit_free(hit);
    }
  }
  drumform_close(engine);
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}

int main(int argc, char** argv) {
  if (argc < 2) return std::printf("drumform-kit-test <model.gguf> [cpu]\n"), 2;
  if (argc > 2 && std::string(argv[2]) == "ideas") return renderIdeas(argv[1]);
  std::array<PadRequest, PADS> requests;
  const auto fill = [&](Kit& kit) {
    for (int i = 0; i < PADS; i++) {
      drumform_starter(&requests[i].settings, i);
      requests[i].prompt = requests[i].settings.prompt;
      kit.set(i, requests[i]);
    }
  };
  std::array<SamplePtr, PADS> samples, other;
  {
    Kit kit, second;
    kit.setRate(48000);
    fill(kit);
    kit.configure("missing.gguf", argc > 2 ? argv[2] : "");
    kit.activate();
    wait(kit);
    expect(kit.state() == Kit::State::failed && !kit.message().empty(), "a missing model is reported");
    kit.configure(argv[1], argc > 2 ? argv[2] : "");
    const double seconds = wait(kit);
    std::printf("     whole kit in %.2f s on %s\n", seconds, kit.message().c_str());
    kit.collect(samples);
    bool all = true;
    for (int i = 0; i < PADS; i++) all = all && samples[i] && samples[i]->rate == 48000 && samples[i]->audio[0].size() > 80000;
    expect(all, "every pad has a sample at the host's rate");

    auto edit = requests[0];
    edit.settings.tone[0] = 3;
    kit.set(0, edit);
    std::printf("     a tone edit in %.3f s\n", wait(kit));
    const auto before = samples[0];
    kit.collect(samples);
    expect(samples[0] != before && samples[0]->audio[0] != before->audio[0], "an edit replaces the sample");
    for (int i = 0; i < 40; i++) { // a dragged knob
      edit.settings.held = 1u << DRUMFORM_DECAY;
      edit.settings.knobs[DRUMFORM_DECAY] = -2 + i * .1f;
      kit.set(0, edit);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::printf("     settled %.2f s after a drag\n", wait(kit));
    expect(kit.hit(0) && std::abs(kit.hit(0)->controls[DRUMFORM_DECAY] - 1.9f) < 1e-4f, "the last value wins");
    edit.settings.hz = 5; // out of range
    kit.set(0, edit);
    wait(kit);
    expect(!kit.error(0).empty() && kit.hit(0), "a bad request keeps the last hit");
    kit.set(0, requests[0]);
    wait(kit);
    expect(kit.error(0).empty(), "and the next good one clears the error");

    kit.setRate(96000);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    kit.collect(samples);
    expect(samples[5]->rate == 96000, "a new sample rate converts the samples");

    second.setRate(96000);
    fill(second);
    second.configure(argv[1], argc > 2 ? argv[2] : "");
    second.activate();
    std::printf("     a second instance in %.2f s\n", wait(second));
    second.collect(other);
    expect(other[3] && other[3]->audio == samples[3]->audio, "two instances agree");

    const auto folder = (std::filesystem::temp_directory_path() / "drumform-kit-test").string();
    const auto a = saveHit(folder, requests[0], *kit.hit(0)), b = saveHit(folder, requests[0], *kit.hit(0));
    expect(a != b && std::filesystem::file_size(a) > 500000, "saving never replaces a file");
    std::printf("     %s\n", a.c_str());
    std::filesystem::remove(a);
    std::filesystem::remove(b);
    edit.settings.hz = 0;
    edit.settings.seed = 5;
    kit.set(0, edit); // and quit while it renders
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }
  expect(samples[0] && !samples[0]->audio[0].empty(), "samples outlive the kit");
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}
