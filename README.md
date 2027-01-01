# drumform.cpp

A C++ port of [Drumform](https://github.com/sebastienlarivee/drumform), Sebastien Larivee's open-source neural drum synthesizer, on [ggml](https://github.com/betweentwomidnights/ggml). Describe a kick, snare, clap, hat, cymbal or percussion hit and get a 44.1 kHz WAV. It comes with a six-pad instrument that runs the model inside your DAW.

![The Drumform plug-in with six pads, a prompt, a waveform and its controls](docs/plugin.png)

The model, its training and its sound are all Sebastien's work. Try his [Studio in the browser](https://huggingface.co/spaces/sebastienlarivee/drumform), and see [his repository](https://github.com/sebastienlarivee/drumform) for the architecture and fine-tuning.

## Install

[The latest release](https://github.com/betweentwomidnights/drumform.cpp/releases/latest) has the plug-in with its standalone app, and the command line tool, for Windows and for macOS 13.3 or later on Apple silicon.

1. Copy `Drumform.vst3` to `C:\Program Files\Common Files\VST3` on Windows or `~/Library/Audio/Plug-Ins/VST3` on macOS. The app runs from any folder.
2. Open Drumform and click **download model**. That is once per computer, and 318 MB.

Or download [`drumform-v1-f16.gguf`](https://huggingface.co/thepatch/drumform-v1-GGUF/resolve/main/drumform-v1-f16.gguf?download=true) yourself, and put it in `models` in the [settings folder](#plug-in) or choose it in the window. The command line tool needs its path.

## Models

Sebastien's weights, converted to GGUF, are at [thepatch/drumform-v1-GGUF](https://huggingface.co/thepatch/drumform-v1-GGUF). You need one file.

| File | Size | Against the original |
| --- | --- | --- |
| `drumform-v1-f16.gguf` (default) | 304 MiB | very close |
| `drumform-v1-f32.gguf` | 510 MiB | the reference |
| `drumform-v1-q8_0.gguf` | 207 MiB | the same kind of hit, with small differences |

To convert the [official weights](https://huggingface.co/sebastienlarivee/drumform-v1) yourself, use Drumform's own Python environment. `--type` picks `f16`, `f32` or `q8_0`.

```sh
git clone https://github.com/sebastienlarivee/drumform && cd drumform
uv sync --locked && uv pip install gguf
uv run --no-sync drumform fetch
uv run --no-sync python ../drumform.cpp/tools/convert_to_gguf.py <model folder> ../drumform.cpp/models/drumform-v1-f16.gguf
```

The model folder is `models--sebastienlarivee--drumform-v1/snapshots/<revision>` in your Hugging Face cache.

## Build

Clone with the submodules. For the plug-in, also fetch the VST3 SDK, from Git Bash on Windows:

```sh
git clone --recurse-submodules https://github.com/betweentwomidnights/drumform.cpp
cd drumform.cpp/plugin/vendor/iPlug2/Dependencies/IPlug && ./download-vst3-sdk.sh
```

**Windows** needs Visual Studio 2022, and the [Vulkan SDK](https://vulkan.lunarg.com/) or the CUDA toolkit for those backends. `build.cmd` takes `cpu`, `vulkan`, `cuda` or `plugin`.

```powershell
.\build.cmd vulkan
```

**macOS** needs Xcode, and uses Metal:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel                      # command line
cmake -S plugin -B build-plugin -DCMAKE_BUILD_TYPE=Release && cmake --build build-plugin --parallel   # plug-in
```

The command line tool should also build on Linux, with `-DDRUMFORM_VULKAN=ON` or `-DDRUMFORM_CUDA=ON`, but nobody has tried it yet. [Making a release](releases/README.md) explains the signed builds.

## Command line

```sh
drumform-cli snare snare.wav --prompt "short papery snare in a small room" --seed 701
drumform-cli kick kick.wav --starter --count 8
drumform-cli hat hat.wav --prompt "tr909 sizzly" --knob decay=-1 --tone air=3
drumform-cli kick kick.wav --prompt "warm" --adapter kick-kit.safetensors
```

Run it without arguments for every option. WAVs carry their settings, so Drumform Studio and `drumform recall` can open them.

[`include/drumform.h`](include/drumform.h) is the C API. Keep one engine open: it remembers the last hit of each instrument, so edits to timing, tone, width or pitch skip the network.

## Plug-in

The build makes a standalone app and a VST3 in `build-plugin/out`. ggml and its GPU backend are linked in, so there is nothing else to install. The plug-in looks for the model in `models` in its settings folder, or choose the file in the window.

When there is no model, **download model** gets `drumform-v1-f16.gguf` from Hugging Face with the system's curl, and checks its size and SHA-256. Cancel keeps what has arrived, and the next download carries on from there. Other open windows load the model when it is done. Nothing is downloaded until you click.

- **Pads** follow the General MIDI drum map: kick 36, snare 38, clap 39, hat 42, cymbal 49, perc 45. Velocity sets how loud a hit is, not its tone.
- **The dice** rolls a prompt idea for the selected drum and keeps the seed. **New take** keeps the prompt and rolls the seed, and `<` goes back.
- **The `...` button** edits the dice's prompts. Lists are text files in `Dice` in the settings folder, with a `[kick]` heading and so on, so you can also write or share them outside the plug-in.
- **Reload every hit** plays another take of the prompt on every strike. Takes are rendered ahead and swapped in at the strike, so there is no wait. When you play faster than the GPU renders, it repeats the take you heard longest ago. Lower **variation** to stay closer to the sound you started from, and switch reload off to keep the last take you heard. Sliders can move while it reloads, so you can automate them. Timing, tone and transpose follow within a fraction of a second. The others shape new takes, so they trail by a second or two on a fast GPU, and by 4 to 5 seconds on an M4. A bounce waits for the network, so every hit in it is a new take and not one you heard before.
- **Follow hits** shows each drum as it is hit, with its waveform, prompt and sliders. Of drums hit together it shows the kick or snare before the hat. It holds still while the mouse is below the pads, so nothing moves under your hand. Leave it off to watch one drum change as it reloads.
- **One drum** makes every note play the selected drum and renders only that one. Use it to put a Drumform on each pad of an Ableton Drum Rack, with its own effects and macros.
- **Controls** on auto follow the prompt and seed. Drag one to hold it there, and double-click to let it go. Attack, body and decay show milliseconds and always come in that order, so dragging one past another pushes it along. When automation crosses them, the earlier one pushes the later ones.
- **Hold all** holds every control where the hit on show has it, so you can change the prompt or reload takes and keep its shape.
- **Fine-tune** makes a drum sound like a kit you trained. Drop its `.safetensors` file on the window, or add it from the button's menu. See [Fine-tunes](#fine-tunes).
- **Tune to** aims the kick at a pitch in Hz, with the nearest note beside it. It waits while transpose or the pitch control is set.
- **Keep timing** holds the envelope while you transpose, instead of stretching it.
- **Drag the waveform** into a track or folder to take the WAV. Files are kept in `Music\Drumform`.
- **Open** or drop a WAV or preset from Drumform Studio to load it on its drum's pad. Studio opens the files saved here too. A sound made with a fine-tune needs that fine-tune here too, and says so when it is missing.
- **Kits** save all six pads as a folder of WAVs in `Music\Drumform\Kits`. Any folder of Drumform files loads as a kit.
- Projects store the settings, not the audio, and render the kit again when they open.

Saved hits and kits go to your music folder. Everything else is in the settings folder:

| System | Settings folder |
| --- | --- |
| Windows | `%LOCALAPPDATA%\Drumform` |
| macOS | `~/Library/Application Support/Drumform` |
| Linux | `$XDG_DATA_HOME/Drumform`, or `~/.local/share/Drumform` when that is not set |

Add `-DDRUMFORM_EMBED_DEV_PATHS=OFF` for builds you share. Development builds also look for models in this checkout, which puts its path in the binary.

## Fine-tunes

Drumform can learn the character of your own samples, one drum at a time. Training runs in Sebastien's Python project, and [his guide](https://github.com/sebastienlarivee/drumform/blob/main/training/README.md) explains it:

```sh
uv run --locked python training/finetune.py kick ./my-kicks kick-kit.safetensors --steps 100 --batch 4
```

The result is a 3 KB file that works here as it is, with any of the GGUF models. It renders as fast as the base model, and each pad can have its own. It sets the timbre of the body, so it does not change stereo width or long cymbal tails, and it replaces the style seed.

The plug-in keeps fine-tunes in Drumform Studio's folder, so both see the same ones: `%LOCALAPPDATA%\drumform\kits` on Windows, and `~/.local/share/drumform/kits` or `$XDG_DATA_HOME/drumform/kits` elsewhere. Projects and saved hits store which fine-tune they use, not the file itself. To move one to another computer, take the file along.

## Speed

A two-second hit on a laptop RTX 5070 and Core Ultra 9 275HX, once the model is loaded:

| Backend | Time |
| --- | --- |
| Vulkan | 0.4 to 0.8 s |
| CUDA | 0.5 to 0.9 s |
| CPU, 8 threads | about 5 s |

On a MacBook Air with an M4, Metal takes 1.3 to 1.8 s, or about 3 s for hats and cymbals. The CPU takes about 16 s for a snare.

The first hit after starting takes a few seconds longer on Vulkan while it prepares shaders. On macOS the first start of a new version takes 5 to 15 s longer for the same reason.

## Accuracy

`drumform-parity` compares every stage with the Python engine, over 21 requests that cover each instrument, detail mode and tail, and a fine-tune. It needs a reference file, made in Drumform's environment with `python tools/reference.py refdata/reference.gguf`.

On the CPU with `f32` weights, finished hits differ from Python's by -82 dB or less. GPUs calculate in lower precision, and hits there differ by about -50 dB. Natural cymbal tails can end a few milliseconds apart.

Transposition is the one deliberate difference. Python uses soxr and this port has its own resampler to the same targets, so transposed hits are close but not identical.

## License

[MIT](LICENSE), like Drumform and its weights. See [third-party components](THIRD_PARTY.md).
