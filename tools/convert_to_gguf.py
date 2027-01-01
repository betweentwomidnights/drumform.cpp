"""Convert a drumform-v1 model folder to one GGUF file.

  python tools/convert_to_gguf.py <drumform-v1 folder> models/drumform-v1-f16.gguf --type f16

Needs numpy, safetensors and gguf. The folder is what `drumform fetch` prints. Every file is checked
against the release's manifest.json before it is read. --type sets the generator's weight matrices:
f32 (exact), f16 or q8_0. The small networks, biases and lookup tables always stay f32 or f64.
"""

import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

NETS = ("body", "bridge", "filament", "needle", "lens", "tail", "intent", "style", "stereo", "scales")
CLASSES = ("kick", "snare", "clap", "hat", "cymbal", "perc")


def checked(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest.get("format") != 2 or manifest.get("architecture") != "tonal704":
        raise SystemExit("Expected a drumform-v1 (tonal704, format 2) model folder")
    for name, entry in manifest["files"].items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                raise SystemExit(f"Checksum mismatch: {name}")
    return hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--type", choices=("f32", "f16", "q8_0"), default="f16")
    args = p.parse_args()

    digest = checked(args.model)
    w = gguf.GGUFWriter(str(args.out), "drumform")
    w.add_name("Drumform v1")
    w.add_author("Sebastien Larivee")
    w.add_license("MIT")
    w.add_url("https://huggingface.co/sebastienlarivee/drumform-v1")
    w.add_uint32("drumform.format", 1)
    w.add_string("drumform.manifest_sha256", digest)
    w.add_string("drumform.weight_type", args.type)
    w.add_array("drumform.classes", list(CLASSES))

    vocab = json.loads((args.model / "vocabulary.json").read_bytes())
    w.add_array("drumform.profiles", vocab["profiles"])
    w.add_array("drumform.words", vocab["words"])
    tokens = json.loads((args.model / "potion/tokenizer.json").read_text("utf-8"))["model"]["vocab"]
    ordered = sorted(tokens, key=tokens.get)
    assert [tokens[t] for t in ordered] == list(range(len(ordered)))
    w.add_array("drumform.tokens", ordered)

    big = {
        "f32": None,
        "f16": gguf.GGMLQuantizationType.F16,
        "q8_0": gguf.GGMLQuantizationType.Q8_0,
    }[args.type]

    def add(name, a):
        a = np.ascontiguousarray(a)
        if name.startswith("body.") and big is not None and a.ndim == 2 and min(a.shape) >= 320 and a.shape[1] % 32 == 0:
            a = gguf.quants.quantize(a.astype(np.float32), big)
            w.add_tensor(name, a, raw_dtype=big)
        else:
            w.add_tensor(name, a)

    for net in NETS:
        for key, a in load_file(args.model / "weights" / f"{net}.safetensors").items():
            if (net, key) in (("body", "weights"), ("tail", "weights")):
                continue  # loss weights
            if a.ndim == 4 and a.shape[2:] == (1, 3):
                # A 3-tap convolution as one matrix over [x(t-d), x(t), x(t+d)].
                a = a[:, :, 0].transpose(0, 2, 1).reshape(a.shape[0], -1)
            add(f"{net}.{key}", a)
    for key, a in load_file(args.model / "weights/conditioning.safetensors").items():
        if a.ndim > 4:  # GGUF's limit
            a = a.reshape(*a.shape[:3], -1)
        w.add_tensor(f"cond.{key}", np.ascontiguousarray(a))
    w.add_tensor("potion.embeddings", load_file(args.model / "potion/model.safetensors")["embeddings"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{args.out}: {args.out.stat().st_size / 2**20:.0f} MiB, manifest {digest[:12]}")


if __name__ == "__main__":
    main()
