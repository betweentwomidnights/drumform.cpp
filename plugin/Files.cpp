#include "Files.h"
#include "Ideas.h"
#include "preset.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {
std::string utf8(const fs::path& path) {
  const auto text = path.u8string();
  return {text.begin(), text.end()};
}
std::string lower(std::string text) {
  for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}
std::string trim(const std::string& text, const char* ends = " \t\r\n") {
  const size_t first = text.find_first_not_of(ends);
  return first == std::string::npos ? "" : text.substr(first, text.find_last_not_of(ends) - first + 1);
}
std::vector<fs::path> entries(const std::string& folder) {
  std::vector<fs::path> found;
  std::error_code error;
  for (fs::directory_iterator it(fs::u8path(folder), error), end; !error && it != end; it.increment(error)) found.push_back(it->path());
  std::sort(found.begin(), found.end());
  return found;
}
std::string number(double value) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.6g", value);
  std::replace(text, text + std::char_traits<char>::length(text), ',', '.'); // hosts can change the decimal point
  return text;
}
// Studio's rule for the names of fine-tunes.
std::string plainName(const std::string& text) {
  std::string name;
  for (const char c : text)
    if (static_cast<unsigned char>(c) < 128 && (std::isalnum(static_cast<unsigned char>(c)) || c == ' ' || c == '_' || c == '-')) name += c;
  name = trim(name).substr(0, 48);
  return name.empty() ? "Kit" : name;
}
std::string tagged(const PadPreset& preset, const drumform_hit& hit) {
  std::string json = hit.preset;
  json.pop_back();
  return json + ",\"pad\":{\"level\":" + number(preset.level) + ",\"reload\":" + (preset.request.reload ? "true" : "false") +
         ",\"variation\":" + number(preset.request.variation) + (preset.fineTune.empty() ? "" : ",\"fineTune\":\"" + plainName(preset.fineTuneName) + "\"") + "}}";
}
constexpr const char* title = "# Drumform dice. One prompt per line, under its drum.";
} // namespace

PadPreset readPreset(const std::string& path) {
  auto read = drumform::read_preset(path);
  PadPreset preset;
  preset.request.settings = read.request;
  preset.request.prompt = read.prompt;
  preset.fineTune = read.adapter;
  if (const auto* pad = read.json.find("pad")) {
    preset.ours = true;
    const auto value = [&](const char* name, double fallback) {
      const auto* found = pad->find(name);
      return found ? found->value : fallback;
    };
    preset.level = std::clamp(value("level", 0), -40., 6.);
    preset.request.reload = value("reload", 0) != 0;
    preset.request.variation = std::clamp(value("variation", 1), 0., 1.);
    if (const auto* name = pad->find("fineTune"); name && !preset.fineTune.empty()) preset.fineTuneName = plainName(name->text);
  }
  return preset;
}

std::string saveHit(const std::string& folder, const PadPreset& preset, const drumform_hit& hit) {
  std::string name = drumform_instrument_name(preset.request.settings.instrument);
  std::string words;
  for (const char c : preset.request.prompt) { // names stay plain ASCII
    if (static_cast<unsigned char>(c) < 128 && std::isalnum(static_cast<unsigned char>(c))) words += c;
    else if (!words.empty() && words.back() != ' ') words += ' ';
    if (words.size() >= 48) break;
  }
  words = trim(words);
  if (!words.empty()) name += " - " + words;
  name += " - " + std::to_string(preset.request.settings.seed);
  const auto directory = fs::u8path(folder);
  fs::create_directories(directory);
  auto path = directory / (name + ".wav");
  for (int i = 2; fs::exists(path); i++) path = directory / (name + " (" + std::to_string(i) + ").wav");
  drumform::write_wav(utf8(path), hit, tagged(preset, hit));
  return utf8(path);
}

std::string freeName(const std::string& typed, const std::vector<std::string>& taken) {
  std::string name;
  for (const char c : typed) name += static_cast<unsigned char>(c) < 32 || std::string("<>:\"/\\|?*").find(c) != std::string::npos ? ' ' : c;
  name = trim(name, " .\t");
  if (name.empty()) throw std::runtime_error("Type a name first");
  const auto used = [&](const std::string& other) {
    return std::any_of(taken.begin(), taken.end(), [&](const std::string& t) { return lower(t) == lower(other); });
  };
  std::string result = name;
  for (int i = 2; used(result); i++) result = name + " " + std::to_string(i);
  return result;
}

std::vector<std::string> kitNames(const std::string& folder) {
  std::vector<std::string> names;
  std::error_code error;
  for (const auto& entry : entries(folder)) if (fs::is_directory(entry, error)) names.push_back(utf8(entry.filename()));
  return names;
}

std::string saveKit(const std::string& folder, const std::string& typed, const std::array<PadPreset, PADS>& presets, const std::array<HitPtr, PADS>& hits) {
  if (std::any_of(hits.begin(), hits.end(), [](const HitPtr& hit) { return !hit; })) throw std::runtime_error("Wait for all six pads to render first");
  const auto name = freeName(typed, kitNames(folder));
  const auto directory = fs::u8path(folder) / fs::u8path(name);
  fs::create_directories(directory);
  for (int i = 0; i < PADS; i++) drumform::write_wav(utf8(directory / (std::string(drumform_instrument_name(i)) + ".wav")), *hits[i], tagged(presets[i], *hits[i]));
  return name;
}

std::vector<PadPreset> readKit(const std::string& folder) {
  std::vector<PadPreset> kit;
  for (const auto& entry : entries(folder)) {
    const auto type = lower(utf8(entry.extension()));
    if (type != ".wav" && type != ".json") continue;
    try {
      auto preset = readPreset(utf8(entry));
      if (std::none_of(kit.begin(), kit.end(), [&](const PadPreset& p) { return p.request.settings.instrument == preset.request.settings.instrument; }))
        kit.push_back(std::move(preset));
    } catch (const std::exception&) {
      // A folder can hold other samples too.
    }
  }
  if (kit.empty()) throw std::runtime_error("No Drumform sounds in this folder");
  return kit;
}

static FineTune readFineTune(const fs::path& path) {
  char error[512] = "";
  FineTune tune;
  tune.adapter = AdapterPtr(drumform_adapter_open(utf8(path).c_str(), error, sizeof(error)),
                            [](const drumform_adapter* a) { drumform_adapter_close(const_cast<drumform_adapter*>(a)); });
  if (!tune.adapter) throw std::runtime_error(error);
  tune.name = utf8(path.stem());
  const auto end = "-" + std::string(drumform_adapter_id(tune.adapter.get()), 12);
  if (tune.name.size() > end.size() && !tune.name.compare(tune.name.size() - end.size(), end.size(), end)) tune.name.resize(tune.name.size() - end.size());
  return tune;
}

std::vector<FineTune> fineTunes(const std::string& folder) {
  std::vector<FineTune> found;
  for (const auto& entry : entries(folder)) {
    if (lower(utf8(entry.extension())) != ".safetensors") continue;
    try {
      found.push_back(readFineTune(entry));
    } catch (const std::exception&) {
      // Studio skips these too.
    }
  }
  return found;
}

FineTune addFineTune(const std::string& folder, const std::string& path) {
  auto tune = readFineTune(fs::u8path(path));
  const std::string id = drumform_adapter_id(tune.adapter.get());
  for (const auto& known : fineTunes(folder)) if (id == drumform_adapter_id(known.adapter.get())) return known;
  tune.name = plainName(tune.name);
  const auto directory = fs::u8path(folder);
  fs::create_directories(directory);
  fs::copy_file(fs::u8path(path), directory / (tune.name + "-" + id.substr(0, 12) + ".safetensors"));
  return tune;
}

DiceList builtInDice() {
  DiceList list;
  for (int pad = 0; pad < PADS; pad++) list[pad].assign(ideas(pad).begin(), ideas(pad).end());
  return list;
}

std::vector<std::string> diceNames(const std::string& folder) {
  std::vector<std::string> names;
  for (const auto& entry : entries(folder)) if (lower(utf8(entry.extension())) == ".txt") names.push_back(utf8(entry.stem()));
  return names;
}

DiceList readDice(const std::string& folder, const std::string& name) {
  std::ifstream file(fs::u8path(folder) / fs::u8path(name + ".txt"));
  if (!file) throw std::runtime_error("The dice list " + name + " is gone");
  DiceList list;
  int pad = -1;
  for (std::string line; std::getline(file, line);) {
    if (!line.compare(0, 3, "\xEF\xBB\xBF")) line.erase(0, 3); // Notepad
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    if (line.front() == '[' && line.back() == ']') {
      const auto drum = lower(trim(line.substr(1, line.size() - 2)));
      pad = -1;
      for (int i = 0; i < PADS; i++) if (drum == drumform_instrument_name(i)) pad = i;
    } else if (pad >= 0 && std::find(list[pad].begin(), list[pad].end(), line) == list[pad].end()) list[pad].push_back(line);
  }
  return list;
}

void writeDice(const std::string& folder, const std::string& name, const DiceList& list) {
  const auto directory = fs::u8path(folder);
  fs::create_directories(directory);
  const auto path = directory / fs::u8path(name + ".txt"), draft = directory / fs::u8path(name + ".tmp");
  {
    std::ofstream file(draft, std::ios::trunc);
    file << title << '\n';
    for (int pad = 0; pad < PADS; pad++) {
      file << "\n[" << drumform_instrument_name(pad) << "]\n";
      for (const auto& prompt : list[pad]) file << prompt << '\n';
    }
    file.close();
    if (!file) throw std::runtime_error("Could not write the dice list");
  }
  fs::rename(draft, path); // replaces the old list in one step
}
