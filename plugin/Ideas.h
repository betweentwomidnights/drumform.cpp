// Ideas.h: prompts for the dice, by pad.
//
// The first lines of each list are Drumform's own examples, from its starters and docs. The rest
// stay with the traits, genres, rooms and machines the model has learned for that drum, and
// "drumform-kit-test <model> ideas" renders them all.
#pragma once

#include "drumform.h"

#include <vector>

inline const std::vector<const char*>& ideas(int pad) {
  static const std::vector<const char*> lists[DRUMFORM_INSTRUMENTS] = {
    { // kick
      "techno, heavy, Playboi Carti",
      "boomy 808 with a long sub tail", "short punchy house kick", "dusty boom bap kick off an old record",
      "hard techno, distorted and clipped", "soft round kick in a warm room", "deep house, smooth and low",
      "hardstyle, harsh, diving pitch", "clicky and tight, drum and bass", "analog drum machine, tonal and deep",
      "acoustic rock kick, woody beater", "lofi tape kick, soft and dark", "phonk, crunchy and bitcrushed",
      "hollow wooden thump", "rubbery afro house kick", "industrial, metallic and noisy", "jazz kick, open and roomy",
      "trap, punchy with a strong click", "glitchy sci fi zap", "dancehall, heavy and short", "vintage drum machine, thin and snappy",
      "ambient, muffled and far away" },
    { // snare
      "an old Motown recording", "short papery snare in a small room", "dusty roomy backbeat",
      "crisp trap snare, bright and snappy", "fat rock snare in a big room", "tight jazz snare with loose wires",
      "lofi hip hop, soft and dusty", "ringing metal snare, loud and tonal", "808 snare, hissy and short",
      "gritty boom bap, crunchy", "analog drum machine, fizzy", "dubstep, huge and distorted",
      "woody cross stick, hollow", "techno, harsh and metallic", "synth snare with a long noise tail",
      "reggaeton, snappy and dry", "drum and bass, bright and punchy", "bitcrushed 8 bit", "plugg, glassy and light",
      "rattling old marching drum", "house, tight and bright", "industrial hit on sheet metal" },
    { // clap
      "electronic clap in a house tune",
      "finger snap, dry and close", "real hands in a small room", "808 clap, hissy and wide",
      "trap clap, bright and snappy", "layered snare clap, punchy", "dusty boom bap clap", "techno, harsh and dry",
      "group of people clapping in a hall", "lofi tape clap, soft", "glassy digital clap", "afro house, woody and loose",
      "crunchy bitcrushed clap", "deep house, smooth and wide", "hollow plastic slap", "rnb finger snap, warm and roomy",
      "analog drum machine, fizzy", "thin clicky clap", "rage, harsh and distorted", "pop, clean and wide" },
    { // hat
      "closed hat with a woody stick tip",
      "open hat, long and sizzly", "tight trap hat, crisp", "909 open hat, bright", "808 closed hat, thin and short",
      "dusty boom bap hat", "techno, metallic and hissy", "jazz hat with a soft stick", "half open rock hat, loose and trashy",
      "lofi tape hat, dark and soft", "glassy digital tick", "crunchy bitcrushed hat", "shaker like, soft and grainy",
      "foley, a spray can", "house open hat, clean", "garage, snappy and clicky", "rage, harsh and noisy",
      "drum and bass, bright and tight", "hollow plastic tick", "analog drum machine, fizzy", "dancehall, dry and short",
      "hyperpop, sharp and glitchy" },
    { // cymbal
      "defined ride ping over a smooth wash",
      "dark jazz ride, soft stick", "bright rock crash", "long shimmering crash", "trashy china, harsh and short",
      "splash, quick and glassy", "ride bell, tonal and glassy", "lofi crash, soft and hissy", "808 cymbal, metallic",
      "washy crash in a big room", "soft mallet hit, hollow", "metal crash, loud and aggressive", "sizzly ride, warm and vintage",
      "bitcrushed digital crash", "techno ride, steady and metallic", "boom bap ride, woody", "thin paper crash",
      "synth cymbal, airy and smooth", "house ride, bright and thin", "weird, rattling scrap metal" },
    { // perc
      "conga", "woody conga", "small hollow wooden block",
      "djembe slap, dry", "low floor tom, warm and round", "cowbell, 808", "shaker, soft and grainy",
      "bongo, high and tight", "rimshot, clicky and dry", "metal bell, long and glassy", "tabla, tonal and short",
      "rack tom in a big room", "foley, keys on a table", "glitchy digital blip", "afro percussion, woody and loose",
      "bottle hit, glassy", "tambourine, bright and rattling", "synth tom, diving", "latin timbale, ringing",
      "dub techno stab of noise", "clave, hollow and bright", "industrial clank on a pipe", "rubbery plastic pluck",
      "modular synth perc, weird" }};
  return lists[pad];
}
