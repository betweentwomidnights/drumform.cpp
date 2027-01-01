// Files.h: presets, kits and dice lists on disk. Paths are UTF-8, and everything throws on failure.
//
// Presets are Drumform's own: a JSON file, or a WAV that carries one. A kit is a folder of them, one
// per drum, so Drumform Studio can open each hit and any sampler can play the folder.
#pragma once

#include "Kit.h"

// What the plug-in adds to a preset, under "pad". Drumform ignores it.
struct PadPreset {
  PadRequest request;
  double level = 0; // dB
  bool ours = false;
  std::string fineTune, fineTuneName; // the id of the one it needs, or empty. Ours also have its name.
};
PadPreset readPreset(const std::string& path);

// Saves a hit as "<instrument> - <prompt> - <seed>.wav", without replacing other files. Returns its path.
std::string saveHit(const std::string& folder, const PadPreset& preset, const drumform_hit& hit);

// Names of the folders or lists in a folder, sorted. Empty when there is none.
std::vector<std::string> kitNames(const std::string& folder);
// Saves six hits as a new folder and returns its name, which gets a number when it is taken.
std::string saveKit(const std::string& folder, const std::string& name, const std::array<PadPreset, PADS>& presets, const std::array<HitPtr, PADS>& hits);
// The first preset for each drum in a folder. Other files are skipped.
std::vector<PadPreset> readKit(const std::string& folder);

// Fine-tunes, in the folder that Drumform Studio keeps them in, so that both see the same ones.
struct FineTune {
  AdapterPtr adapter;
  std::string name;
};
std::vector<FineTune> fineTunes(const std::string& folder); // other files are skipped
// Copies a .safetensors file into the folder, named as Studio does.
FineTune addFineTune(const std::string& folder, const std::string& path);

// The dice's prompts for each drum: a text file with a [kick] heading and so on, one prompt per line.
using DiceList = std::array<std::vector<std::string>, PADS>;
DiceList builtInDice();
std::vector<std::string> diceNames(const std::string& folder);
DiceList readDice(const std::string& folder, const std::string& name);
void writeDice(const std::string& folder, const std::string& name, const DiceList& list);
// A file name from what someone typed, numbered when `taken` has it.
std::string freeName(const std::string& typed, const std::vector<std::string>& taken);
