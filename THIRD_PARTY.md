# Third-party components

| Component | Where | License |
| --- | --- | --- |
| [Drumform](https://github.com/sebastienlarivee/drumform) by Sebastien Larivee. This is a port of its code, and the vocabulary in `src/words_generated.h` is taken from it. | `src/` | MIT |
| [Drumform v1 weights](https://huggingface.co/sebastienlarivee/drumform-v1) | the GGUF files | MIT |
| [Potion Base 8M](https://huggingface.co/minishlab/potion-base-8M) by MinishLab, embeddings and tokenizer | inside the GGUF files | MIT |
| [ggml](https://github.com/ggml-org/ggml), from [our fork](https://github.com/betweentwomidnights/ggml) | `ggml/` | MIT |
| [pocketfft](https://github.com/mreineck/pocketfft) | `third_party/pocketfft/` | BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) random generator, reimplemented, with its ziggurat tables | `src/rng.cpp`, `src/tables_generated.h` | BSD-3-Clause |
| [iPlug2](https://github.com/iPlug2/iPlug2), from [our fork](https://github.com/betweentwomidnights/iPlug2) | `plugin/vendor/iPlug2/` | zlib-style, see its `LICENSE.txt` |
| [VST3 SDK](https://github.com/steinbergmedia/vst3sdk) | fetched separately | MIT |
| Roboto, in the plug-in | from iPlug2 | Apache-2.0 |
