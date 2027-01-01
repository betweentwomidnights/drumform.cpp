// KitTest.cpp: the plug-in's worker without a host.
//   drumform-kit-test <model.gguf> [cpu]
//   drumform-kit-test <model.gguf> ideas    renders every prompt the dice can roll
//   drumform-kit-test <model.gguf> reload   plays pads that reload, for timing and order
//   drumform-kit-test <model.gguf> automate [lane]   plays a pad that reloads while its sliders move
//   drumform-kit-test <model.gguf> finish   compares edits to a finished hit with full renders
//   drumform-kit-test <model.gguf> times    tries attack, body and decay in every combination
//   drumform-kit-test <model.gguf> tune <file.safetensors>   plays a pad with a fine-tune
//   drumform-kit-test <file or folder>      reads a preset or a kit, and prints it
//   drumform-kit-test <new folder> download   downloads the model there, with interruptions
#include "Download.h"
#include "Files.h"
#include "Ideas.h"
#include "Kit.h"
#include "adapter.h"
#include "engine.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <stdlib.h> // setenv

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

// The finish of a hit changes without the network, and the result is the same as a full render.
static int refinish(const char* model) {
  char error[512] = "";
  for (const int instrument : {DRUMFORM_KICK, DRUMFORM_CYMBAL}) {
    drumform_request r;
    drumform_starter(&r, instrument);
    auto* engine = drumform_open(model, "", 0, error, sizeof(error));
    if (!engine) return std::printf("FAIL %s\n", error), 2;
    auto* plain = drumform_render(engine, &r, nullptr, nullptr, error, sizeof(error));
    const drumform_hit* from = plain;
    std::vector<drumform_hit*> made;
    for (int i = 0; i < 5; i++) {
      r.keep_envelope = i == 4;
      r.tone[0] = i == 0 || i >= 3 ? 4 : 0, r.timing[2] = i == 1 || i >= 3 ? 40 : 0, r.semitones = i == 2 ? -7 : i >= 3 ? 5 : 0;
      auto* full = drumform_render(engine, &r, nullptr, nullptr, error, sizeof(error));
      auto* quick = drumform_refinish(from, &r, error, sizeof(error)); // from the one before
      static constexpr const char* names[] = {"tone", "timing", "transpose", "all three", "and keep timing"};
      std::printf("     %s %s in %.3f s\n", drumform_instrument_name(instrument), names[i], quick ? quick->seconds : 0);
      expect(full && quick && full->frames == quick->frames && std::equal(full->audio, full->audio + full->frames * full->channels, quick->audio) &&
             !std::strcmp(full->preset, quick->preset) && !std::strcmp(full->limited, quick->limited), "a new finish matches a full render");
      drumform_hit_free(full);
      if (quick) made.push_back(quick), from = quick;
    }
    for (auto* hit : made) drumform_hit_free(hit);
    drumform_hit_free(plain);
    drumform_close(engine);
  }
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}

static bool inOrder(const drumform::Times& t, const float* z) {
  double at[3];
  for (int i = 0; i < 3; i++) at[i] = t.center[i] + t.scale[i] * z[i];
  return at[0] >= -2e-6 && at[1] >= at[0] - 2e-6 && at[2] >= at[1] - 2e-6 && at[2] <= drumform::Times::last() + 2e-6;
}

// Attack, body and decay have to come in order. Whatever is asked for, the plan is one that can be made.
static int times(const char* model) {
  using namespace drumform;
  Engine engine(model, "", 0);
  std::mt19937 random(1);
  std::normal_distribution<float> normal;
  constexpr int steps = 9;
  int asked = 0, refused = 0, wrong = 0, touched = 0, clashes = 0, pushed = 0;
  for (int pad = 0; pad < PADS; pad++) {
    const Times t = engine.reader.timeline((Instrument)pad);
    const auto fits = [&](const float* z) { return inOrder(t, z); };
    for (int mask = 1; mask < 8; mask++)
      for (int v = 0; v < steps * steps * steps; v++) {
        const int step[3] = {v % steps, v / steps % steps, v / steps / steps};
        bool repeat = false;
        for (int i = 0; i < 3; i++) repeat |= !(mask >> i & 1) && step[i];
        if (repeat) continue;
        drumform::Request r;
        r.instrument = (Instrument)pad;
        r.seed = random() % 16; // the plan keeps its latest proposals
        r.frozen = v & 1;
        for (auto& b : r.base) b = static_cast<float>(clamp(normal(random), -3, 3));
        for (int i = 0; i < 3; i++) r.held[i] = mask >> i & 1, r.knobs[i] = -3 + 6.f * step[i] / (steps - 1);
        asked++;
        try {
          const Plan plan = engine.reader.plan(r);
          wrong += !fits(plan.z.data());
          bool same = true;
          for (int i = 0; i < 3; i++) same &= !r.held[i] || plan.z[i] == r.knobs[i];
          if (mask == 7) {
            clashes += !fits(r.knobs.data());
            touched += fits(r.knobs.data()) && !same;
          }
        } catch (const std::exception&) {
          refused++;
        }
        // The window's side: the slider in hand stays, as far as its own limits go, and the rest make way.
        for (int moved = 0; moved < 3; moved++) {
          if (!r.held[moved]) continue;
          auto z = r.knobs, alone = r.knobs;
          t.fit({r.held[0], r.held[1], r.held[2]}, z.data(), moved);
          std::array<bool, 3> only{};
          only[moved] = true;
          t.fit(only, alone.data(), moved);
          pushed += std::abs(z[moved] - alone[moved]) > 1e-5f;
          if (mask == 7) pushed += !fits(z.data());
        }
      }
  }
  std::printf("     %d combinations, %d of the %d with all three held clash\n", asked, clashes, PADS * steps * steps * steps);
  expect(!refused && !wrong, "every combination gives times in order");
  expect(!touched, "values that go together stay as they are");
  expect(!pushed, "the slider in hand keeps its place");

  for (int pad = 0; pad < PADS; pad++) // the worst ones, as sound
    for (const bool reversed : {false, true}) {
      drumform_request r;
      drumform_starter(&r, pad);
      r.held = 7;
      for (int i = 0; i < 3; i++) r.knobs[i] = reversed ? 3.f - 3 * i : -3.f;
      try {
        const Hit hit = engine.render(r);
        const bool ok = peak(hit.audio) > .1;
        expect(ok && inOrder(engine.reader.timeline((Instrument)pad), hit.plan.z.data()), (std::string(drumform_instrument_name(pad)) + (reversed ? " from long to short renders" : " with all three at the bottom renders")).c_str());
      } catch (const std::exception& error) {
        std::printf("     %s\n", error.what());
        expect(false, drumform_instrument_name(pad));
      }
    }
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}

static bool near(const PadRequest& a, const PadRequest& b) { return a.sameSound(b) && a.reload == b.reload && a.variation == b.variation; }

static void testFiles(const Kit& kit, const std::array<PadRequest, PADS>& requests) {
  namespace fs = std::filesystem;
  const auto root = fs::temp_directory_path() / "drumform-kit-test";
  fs::remove_all(root); // this test's own folder
  const auto folder = root.string();
  std::array<PadPreset, PADS> presets;
  std::array<HitPtr, PADS> hits;
  for (int i = 0; i < PADS; i++) {
    presets[i].request = requests[i];
    presets[i].request.reload = i == 3;
    presets[i].request.variation = i == 3 ? .25 : 1;
    presets[i].level = -i;
    hits[i] = kit.hit(i);
  }
  const auto a = saveHit(folder, presets[0], *hits[0]), b = saveHit(folder, presets[0], *hits[0]);
  expect(a != b && fs::file_size(a) > 500000, "saving never replaces a file");
  auto wanted = requests[0];
  wanted.settings.detail = DRUMFORM_DETAIL_MICRO, wanted.settings.tail = DRUMFORM_TAIL_FIXED; // files spell out the defaults
  expect(near(readPreset(a).request, wanted), "a saved hit reads back");

  const auto name = saveKit(folder + "/kits", " dusty: one ", presets, hits), again = saveKit(folder + "/kits", "Dusty  one", presets, hits);
  expect(name == "dusty  one" && again == "Dusty  one 2" && kitNames(folder + "/kits").size() == 2, "kits get a clean name of their own");
  std::ofstream(fs::path(folder) / "kits" / name / "another.wav") << "not a wav";
  const auto back = readKit(folder + "/kits/" + name);
  bool same = back.size() == PADS;
  for (const auto& p : back) {
    const int i = p.request.settings.instrument;
    same = same && p.ours && p.level == -i && p.request.reload == (i == 3) && p.request.variation == (i == 3 ? .25 : 1) && p.request.prompt == requests[i].prompt && p.request.settings.seed == requests[i].settings.seed;
  }
  expect(same, "a kit reads back, around files that are not ours");
  for (const char* bad : {"{", "[]", "{\"format\":1}", "{\"format\":2,\"settings\":{\"instrument\":\"kick\"}}", "{\"format\":1,\"settings\":{\"instrument\":\"gong\"}}",
                          "{\"format\":1,\"settings\":{\"instrument\":\"kick\",\"seed\":1e99}}", "{\"format\":1,\"settings\":{\"instrument\":\"kick\",\"knobs\":{\"air\":\"x\"}}}"}) {
    std::ofstream(root / "bad.json") << bad;
    bool refused = false;
    try { readPreset((root / "bad.json").string()); } catch (const std::exception&) { refused = true; }
    if (!refused) std::printf("     accepted %s\n", bad);
    expect(refused, "a broken preset is refused");
  }
  std::ofstream(root / "text.json") << "{\"format\":1,\"settings\":{\"instrument\":\"snare\",\"seed\":7,\"prompt\":\"caf\\u00e9 \\ud83e\\udd41\"}}";
  expect(readPreset((root / "text.json").string()).request.prompt == "caf\xC3\xA9 \xF0\x9F\xA5\x81", "escaped text reads as UTF-8");

  auto list = builtInDice();
  list[2] = {"one clap", "caf\xC3\xA9 clap"};
  writeDice(folder + "/dice", "mine", list);
  writeDice(folder + "/dice", "mine", list); // over itself
  expect(readDice(folder + "/dice", "mine") == list && diceNames(folder + "/dice") == std::vector<std::string>{"mine"}, "a dice list reads back");
  std::ofstream(root / "dice" / "typed.txt", std::ios::binary) << "\xEF\xBB\xBF[Kick]\r\n  thump \r\n\r\n# note\r\nthump\r\n[hat]\r\ntick\r\n[gong]\r\nbong\r\n";
  const auto typed = readDice(folder + "/dice", "typed");
  expect(typed[0] == std::vector<std::string>{"thump"} && typed[3] == std::vector<std::string>{"tick"} && typed[1].empty(), "a list typed in Notepad works");
  fs::remove_all(root);
}

// Plays like the audio thread does: it collects, strikes, and never waits.
static int reload(const char* model) {
  using Clock = std::chrono::steady_clock;
  const auto pause = [](double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); };
  Kit kit;
  Takes takes;
  kit.setRate(48000);
  std::array<PadRequest, PADS> requests;
  for (int i = 0; i < PADS; i++) {
    drumform_starter(&requests[i].settings, i);
    requests[i].prompt = requests[i].settings.prompt;
    kit.set(i, requests[i]);
  }
  kit.configure(model, "");
  kit.activate();
  wait(kit);
  const auto fill = [&](int pad) {
    const auto start = Clock::now();
    while ((kit.refilling() || kit.fresh(pad) < TAKES - 1) && Clock::now() - start < std::chrono::seconds(60)) pause(.002);
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  double slowest = 0;
  const auto hit = [&](int pad) {
    const auto start = Clock::now();
    kit.collect(takes);
    auto sample = kit.strike(takes, pad);
    slowest = std::max(slowest, std::chrono::duration<double>(Clock::now() - start).count());
    return sample;
  };

  const auto first = kit.hit(DRUMFORM_HAT);
  requests[DRUMFORM_HAT].reload = true;
  kit.set(DRUMFORM_HAT, requests[DRUMFORM_HAT]);
  expect(!kit.busy(DRUMFORM_HAT), "switching reload on renders nothing again");
  std::printf("     %d hats ready in %.2f s\n", TAKES - 1, fill(DRUMFORM_HAT));
  expect(hit(DRUMFORM_HAT)->hit == first, "the first strike plays the sound on the pad");

  for (const double rate : {2., 4., 8., 16.}) { // strikes per second
    fill(DRUMFORM_HAT);
    std::set<uint64_t> heard;
    uint64_t last = 0;
    int repeats = 0, strikes = static_cast<int>(rate * 5);
    for (int i = 0; i < strikes; i++) {
      const auto sample = hit(DRUMFORM_HAT);
      repeats += sample->serial == last;
      heard.insert(last = sample->serial);
      pause(1 / rate);
    }
    std::printf("     %4.0f strikes a second: %3d strikes, %3d different takes\n", rate, strikes, static_cast<int>(heard.size()));
    expect(!repeats, "no take plays twice in a row");
    if (rate < 3) expect(static_cast<int>(heard.size()) == strikes, "at two a second every strike is new");
  }
  std::printf("     slowest strike %.3f ms\n", slowest * 1000);
  expect(slowest < .002, "a strike never waits for the network");

  // Variation: how far the takes' controls stray from the sound on the pad.
  for (const double variation : {0., .25, .5}) {
    auto request = requests[DRUMFORM_SNARE];
    request.reload = true;
    request.variation = variation;
    kit.set(DRUMFORM_SNARE, request);
    fill(DRUMFORM_SNARE);
    const auto anchor = kit.hit(DRUMFORM_SNARE);
    auto before = hit(DRUMFORM_SNARE);
    double stray = 0;
    bool differ = true;
    for (int i = 0; i < 6; i++) {
      const auto sample = hit(DRUMFORM_SNARE);
      for (int c = 0; c < DRUMFORM_CONTROLS; c++) if (c != DRUMFORM_WIDTH) stray += std::abs(sample->hit->controls[c] - anchor->controls[c]) / 66;
      differ = differ && sample->hit != anchor && sample->request.variation == variation && sample->audio[0] != before->audio[0];
      before = sample;
    }
    std::printf("     variation %.2f strays %.3f on average\n", variation, stray);
    expect(differ && (variation ? stray > variation * .4 && stray < variation * 1.2 : stray < 1e-5), "takes stray as far as asked, and always differ");
  }

  // Switching it off keeps the take that was heard last.
  hit(DRUMFORM_HAT);
  const auto kept = kit.heard(DRUMFORM_HAT);
  auto request = kept->request;
  request.reload = false;
  kit.set(DRUMFORM_HAT, request);
  expect(!kit.busy(DRUMFORM_HAT) && kit.hit(DRUMFORM_HAT) == kept->hit, "switching it off keeps the last take without a render");
  pause(.7); // longer than a take in progress
  expect(hit(DRUMFORM_HAT) == kept && hit(DRUMFORM_HAT) == kept, "and then it stays put");

  // One drum: the others wait until they are needed.
  kit.select(DRUMFORM_PERC, true);
  const auto perc = kit.hit(DRUMFORM_PERC), clap = kit.hit(DRUMFORM_CLAP);
  for (const int pad : {DRUMFORM_PERC, DRUMFORM_CLAP}) {
    requests[pad].settings.seed++;
    kit.set(pad, requests[pad]);
  }
  wait(kit);
  pause(.6);
  expect(kit.hit(DRUMFORM_PERC) != perc && kit.hit(DRUMFORM_CLAP) == clap && !kit.busy(), "only the selected drum renders");
  kit.select(DRUMFORM_KICK, false);
  wait(kit);
  expect(kit.hit(DRUMFORM_CLAP) != clap, "and the rest catch up afterwards");

  // An edit makes way: the next strikes play it, and its takes follow it.
  request = requests[DRUMFORM_KICK];
  request.reload = true;
  kit.set(DRUMFORM_KICK, request);
  pause(.5);
  request.settings.held = 1u << DRUMFORM_PITCH;
  request.settings.knobs[DRUMFORM_PITCH] = 2;
  kit.set(DRUMFORM_KICK, request);
  std::printf("     an edit while reloading in %.2f s\n", wait(kit));
  fill(DRUMFORM_KICK);
  bool follows = true;
  for (int i = 0; i < TAKES; i++) follows = follows && hit(DRUMFORM_KICK)->hit->controls[DRUMFORM_PITCH] == 2;
  expect(follows, "takes follow an edit");
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}

// Strikes a reloading pad while its sliders move the whole time, as automation does.
static int automate(const char* model, const std::string& only) {
  using Clock = std::chrono::steady_clock;
  Kit kit;
  Takes takes;
  kit.setRate(48000);
  std::array<PadRequest, PADS> requests;
  for (int i = 0; i < PADS; i++) {
    drumform_starter(&requests[i].settings, i);
    requests[i].prompt = requests[i].settings.prompt;
    kit.set(i, requests[i]);
  }
  kit.select(DRUMFORM_SNARE, true);
  kit.configure(model, "");
  kit.activate();
  wait(kit);
  struct Lane { const char* name; double variation; std::function<void(PadRequest&, double)> move; }; // from 0 to 1 and back
  const Lane lanes[] = {
      {"finish", 1, [](PadRequest& r, double x) { r.settings.tone[0] = std::round((x * 24 - 12) * 2) / 2; r.settings.timing[2] = std::round(x * 100 - 50); }},
      {"transpose", 1, [](PadRequest& r, double x) { r.settings.semitones = std::round((x * 24 - 12) * 2) / 2; }},
      {"controls", 1, [](PadRequest& r, double x) { r.settings.held = 1u << DRUMFORM_AIR; r.settings.knobs[DRUMFORM_AIR] = static_cast<float>(x * 6 - 3); }},
      {"controls", .25, [](PadRequest& r, double x) { r.settings.held = 1u << DRUMFORM_AIR; r.settings.knobs[DRUMFORM_AIR] = static_cast<float>(x * 6 - 3); }},
      {"timing", .25, [](PadRequest& r, double x) { r.settings.held = 1u << DRUMFORM_ATTACK; r.settings.knobs[DRUMFORM_ATTACK] = static_cast<float>(x * 6 - 3); }},
      {"variation", 1, [](PadRequest& r, double x) { r.variation = std::round(x * 100) / 100; }},
  };
  for (const auto& lane : lanes)
    if (only.empty() || only == lane.name) for (const double rate : {2., 8.}) { // strikes per second
      auto request = requests[DRUMFORM_SNARE];
      request.variation = lane.variation;
      request.settings.seed = 100 + static_cast<uint32_t>(rate) + static_cast<uint32_t>(&lane - lanes) * 10;
      kit.set(DRUMFORM_SNARE, request);
      wait(kit);
      const double render = kit.hit(DRUMFORM_SNARE)->seconds; // now, with whatever else the GPU has to do
      request.reload = true;
      const auto start = Clock::now();
      const auto now = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
      std::set<uint32_t> heard; // by seed: the same take with other settings is not a new one
      uint32_t last = 0;
      int strikes = 0, repeats = 0;
      double late = 0, worst = 0, failed = 0;
      std::map<uint64_t, double> renders; // what each take took, by serial
      std::vector<std::pair<double, PadRequest>> moves;
      const double warm = std::max(2., render * 3); // until it holds several takes, which is later on a slow GPU
      for (double next = warm; now() < warm + 3;) {
        if (const auto take = kit.heard(DRUMFORM_SNARE)) { // the window follows the take it heard
          request.settings.seed = take->request.settings.seed;
          request.settings.frozen = take->request.settings.frozen;
          std::copy_n(take->request.settings.base, DRUMFORM_CONTROLS, request.settings.base);
        }
        const double x = std::abs(std::fmod(now() / 2, 2) - 1);
        lane.move(request, x);
        kit.set(DRUMFORM_SNARE, request);
        moves.emplace_back(now(), request);
        kit.collect(takes);
        failed += !kit.error(DRUMFORM_SNARE).empty();
        if (now() >= next) {
          const auto sample = kit.strike(takes, DRUMFORM_SNARE);
          renders.emplace(sample->serial, sample->hit->seconds);
          const uint32_t seed = sample->request.settings.seed;
          repeats += seed == last;
          heard.insert(last = seed);
          auto made = moves.rbegin(); // how long ago the sliders were where this take has them
          while (made != moves.rend() && !(sample->request.sameSettings(made->second) && sample->request.sameFinish(made->second))) made++;
          const double age = made == moves.rend() ? now() : now() - made->first;
          late += age, worst = std::max(worst, age);
          strikes++;
          next += 1 / rate;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
      }
      std::printf("     %-9s variation %.2f, %.0f a second: %2d strikes, %2d different, %d repeats", lane.name, lane.variation, rate, strikes, static_cast<int>(heard.size()), repeats);
      std::printf(", a take renders in %.2f s, its settings are %.2f s old and %.2f at worst", render, late / strikes, worst);
      double usual = 0;
      for (const auto& r : renders) usual += r.second / renders.size();
      std::printf(failed ? ", %.0f ticks with an error\n" : "\n", failed);
      expect(!repeats && static_cast<int>(heard.size()) >= std::min<double>(strikes, 3 / std::max(render, usual) * .7), "reload keeps going while a slider moves");
    }

  // A pad whose slider moves leaves time for the others.
  kit.select(DRUMFORM_SNARE, false);
  auto moving = requests[DRUMFORM_SNARE], steady = requests[DRUMFORM_HAT];
  moving.reload = steady.reload = true;
  kit.set(DRUMFORM_SNARE, moving);
  kit.set(DRUMFORM_HAT, steady);
  wait(kit);
  const auto start = Clock::now();
  const auto now = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
  std::set<uint32_t> hats, snares;
  int strikes = 0;
  for (double next = 2; now() < 10;) {
    moving.settings.held = 1u << DRUMFORM_AIR;
    moving.settings.knobs[DRUMFORM_AIR] = static_cast<float>(std::sin(now()));
    kit.set(DRUMFORM_SNARE, moving);
    kit.collect(takes);
    if (now() >= next) {
      hats.insert(kit.strike(takes, DRUMFORM_HAT)->request.settings.seed);
      snares.insert(kit.strike(takes, DRUMFORM_SNARE)->request.settings.seed);
      strikes++, next += 1.25;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
  }
  std::printf("     %d strikes on two pads: %d different hats, %d different snares under a moving slider\n", strikes, static_cast<int>(hats.size()), static_cast<int>(snares.size()));
  expect(static_cast<int>(hats.size()) >= strikes - 1 && static_cast<int>(snares.size()) >= strikes - 1, "a moving slider leaves time for the other pads");
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}

static int fineTune(const char* model, const char* path) {
  namespace fs = std::filesystem;
  expect(drumform::sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" &&
         drumform::sha256("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "hashes are right");
  const auto folder = fs::temp_directory_path() / "drumform-tune-test";
  fs::remove_all(folder);
  const auto kits = (folder / "kits").string(), hits = (folder / "hits").string();
  const auto tune = addFineTune(kits, path);
  const std::string id = drumform_adapter_id(tune.adapter.get());
  const int pad = drumform_adapter_instrument(tune.adapter.get());
  addFineTune(kits, path);
  const auto listed = fineTunes(kits);
  expect(listed.size() == 1 && listed[0].name == tune.name && id == drumform_adapter_id(listed[0].adapter.get()) &&
         fs::exists(fs::path(kits) / (tune.name + "-" + id.substr(0, 12) + ".safetensors")), "a fine-tune is added once, under Studio's name");

  Kit kit;
  Takes takes;
  PadRequest plain, tuned;
  drumform_starter(&plain.settings, pad);
  plain.prompt = plain.settings.prompt;
  tuned = plain;
  tuned.adapter = tune.adapter;
  kit.setRate(48000);
  kit.select(pad, true);
  kit.set(pad, plain);
  kit.configure(model, "");
  kit.activate();
  wait(kit);
  const auto base = kit.hit(pad);
  kit.set(pad, tuned);
  wait(kit);
  const auto hit = kit.hit(pad);
  const auto same = [](const HitPtr& a, const HitPtr& b) { return a && b && a->frames == b->frames && std::equal(a->audio, a->audio + a->frames * a->channels, b->audio); };
  expect(kit.error(pad).empty() && hit != base && !same(hit, base), "a fine-tune changes the sound");
  kit.set(pad, plain);
  wait(kit);
  expect(same(kit.hit(pad), base), "and without it the sound is back");
  kit.set(pad, tuned);
  wait(kit);
  expect(same(kit.hit(pad), hit), "with it again, the same hit");

  PadPreset preset;
  preset.request = tuned;
  preset.fineTune = id, preset.fineTuneName = tune.name;
  const auto read = readPreset(saveHit(hits, preset, *hit));
  expect(read.fineTune == id && read.fineTuneName == tune.name, "a saved hit names its fine-tune");

  auto edited = tuned;
  edited.settings.tone[0] = 3;
  edited.reload = true;
  kit.set(pad, edited);
  wait(kit);
  std::set<uint32_t> heard;
  bool all = true;
  for (int i = 0; i < 6; i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    kit.collect(takes);
    const auto take = kit.strike(takes, pad);
    heard.insert(take->request.settings.seed);
    all = all && std::strstr(take->hit->preset, id.c_str());
  }
  expect(all && heard.size() == 6, "a reloading pad keeps its fine-tune");

  auto lost = plain;
  lost.missing = "it is not here";
  kit.set(pad, lost);
  wait(kit);
  expect(kit.error(pad) == lost.missing, "a missing fine-tune is reported");
  kit.set(pad, tuned);
  wait(kit);
  expect(kit.error(pad).empty() && same(kit.hit(pad), hit), "and the pad plays once it is there");
  auto wrong = tuned;
  wrong.settings.instrument = (pad + 1) % PADS;
  kit.select(wrong.settings.instrument, true);
  kit.set(wrong.settings.instrument, wrong);
  wait(kit);
  expect(!kit.error(wrong.settings.instrument).empty(), "another drum cannot use it");
  fs::remove_all(folder);
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}

static int show(const std::string& path) {
  const auto print = [](const PadPreset& p) {
    const auto& r = p.request.settings;
    std::printf("%s seed %u \"%s\" held %x frozen %d style %lld hz %g detail %d tail %d\n", drumform_instrument_name(r.instrument), r.seed, p.request.prompt.c_str(),
                r.held, r.frozen, static_cast<long long>(r.style_seed), r.hz, r.detail, r.tail);
  };
  try {
    if (std::filesystem::is_directory(path)) for (const auto& p : readKit(path)) print(p);
    else print(readPreset(path));
    return 0;
  } catch (const std::exception& error) {
    return std::printf("%s\n", error.what()), 1;
  }
}

static void offline(bool on) { // curl goes through a proxy that is not there
#if defined(_WIN32)
  _putenv_s("https_proxy", on ? "http://127.0.0.1:9" : "");
#else
  on ? setenv("https_proxy", "http://127.0.0.1:9", 1) : unsetenv("https_proxy");
#endif
}

static int download(const std::filesystem::path& folder) {
  namespace fs = std::filesystem;
  if (fs::exists(folder)) return std::printf("This needs a new folder\n"), 2;
  const auto file = folder / Download::name, part = folder / (std::string(Download::name) + ".part");
  const auto finish = [](Download& download) {
    while (download.running()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::printf("     %s\n", download.message().c_str());
  };
  Download first;
  offline(true);
  first.start(folder);
  finish(first);
  expect(first.failed() && !fs::exists(part), "without a network it fails");
  offline(false);

  first.start(folder);
  while (first.running() && first.progress() < .05f) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  first.stop();
  finish(first);
  const auto kept = fs::exists(part) ? fs::file_size(part) : 0;
  expect(!first.failed() && kept > 0 && !fs::exists(file), "stopping keeps the part");
  {
    Download second, third;
    second.start(folder);
    while (second.running() && second.progress() < .1f) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    first.start(folder);
    third.start(folder);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::printf("     %s\n     %s\n", second.message().c_str(), first.message().c_str());
    expect(fs::file_size(part) > kept && first.message().find("another") == 0, "it carries on from there, and another one waits");
  } // the one that downloads goes away
  finish(first);
  expect(!first.failed() && fs::exists(file) && fs::file_size(file) == Download::size, "the one that waited takes over");
  expect(std::distance(fs::directory_iterator(folder), fs::directory_iterator()) == 1, "nothing else is left in the folder");
  if (failures) return 1;

  fs::rename(file, part);
  {
    std::fstream damaged(part, std::ios::in | std::ios::out | std::ios::binary);
    damaged.seekp(Download::size / 2);
    damaged.write("damage", 6);
  }
  const auto start = std::chrono::steady_clock::now();
  first.start(folder);
  finish(first);
  std::printf("     checked in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  expect(first.failed() && !fs::exists(file) && !fs::exists(part), "a damaged download is deleted");
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}

int main(int argc, char** argv) {
  if (argc < 2) return std::printf("drumform-kit-test <model.gguf> [cpu]\n"), 2;
  if (argc > 2 && std::string(argv[2]) == "download") return download(std::filesystem::u8path(argv[1]));
  if (const auto type = std::filesystem::path(argv[1]).extension(); type != ".gguf") return show(argv[1]);
  if (argc > 2 && std::string(argv[2]) == "ideas") return renderIdeas(argv[1]);
  if (argc > 2 && std::string(argv[2]) == "reload") return reload(argv[1]);
  if (argc > 2 && std::string(argv[2]) == "automate") return automate(argv[1], argc > 3 ? argv[3] : "");
  if (argc > 2 && std::string(argv[2]) == "finish") return refinish(argv[1]);
  if (argc > 2 && std::string(argv[2]) == "times") return times(argv[1]);
  if (argc > 3 && std::string(argv[2]) == "tune") return fineTune(argv[1], argv[3]);
  std::array<PadRequest, PADS> requests;
  const auto fill = [&](Kit& kit) {
    for (int i = 0; i < PADS; i++) {
      drumform_starter(&requests[i].settings, i);
      requests[i].prompt = requests[i].settings.prompt;
      kit.set(i, requests[i]);
    }
  };
  Takes samples, other;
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
    for (int i = 0; i < PADS; i++) all = all && samples[i][0] && !samples[i][1] && samples[i][0]->rate == 48000 && samples[i][0]->audio[0].size() > 80000;
    expect(all, "every pad has a sample at the host's rate");

    auto edit = requests[0];
    edit.settings.tone[0] = 3;
    kit.set(0, edit);
    std::printf("     a tone edit in %.3f s\n", wait(kit));
    const auto before = samples[0][0];
    kit.collect(samples);
    expect(samples[0][0] != before && samples[0][0]->audio[0] != before->audio[0], "an edit replaces the sample");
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
    expect(samples[5][0]->rate == 96000, "a new sample rate converts the samples");

    second.setRate(96000);
    fill(second);
    second.configure(argv[1], argc > 2 ? argv[2] : "");
    second.activate();
    std::printf("     a second instance in %.2f s\n", wait(second));
    second.collect(other);
    expect(other[3][0] && other[3][0]->audio == samples[3][0]->audio, "two instances agree");

    testFiles(kit, requests);
    edit.settings.hz = 0;
    edit.settings.seed = 5;
    kit.set(0, edit); // and quit while it renders
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }
  expect(samples[0][0] && !samples[0][0]->audio[0].empty(), "samples outlive the kit");
  std::printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures != 0;
}
