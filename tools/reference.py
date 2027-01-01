"""Save what the Python engine computes at each stage, for tests/parity.cpp.

  python tools/reference.py refdata/reference.gguf

Run it with drumform's own Python environment, plus the gguf package. Runs on the CPU in float32.
"""

import sys
from pathlib import Path

import gguf
import numpy as np
import torch

from drumform import CLASSES, Engine, starter
from drumform.dsp import decode as synth
from drumform.finish import continuation, sculpt, tuning
from drumform.prompts import settings as cfg, timbre
from drumform.weights import MANIFEST_SHA256
from safetensors.numpy import save_file

out = {}


def put(name, a, kind=np.float64):
    a = np.asarray(a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a)
    out[name] = np.ascontiguousarray(a).astype(kind).reshape(-1)


# Requests for the end-to-end check. Each also exercises a stage the others do not.
CASES = [
    *(starter(k) for k in CLASSES),
    dict(instrument="kick", seed=11, prompt="", hz=55),
    dict(instrument="kick", seed=12, prompt="not clicky, warm", detail="needle", semitones=-3, keep_envelope=True),
    dict(instrument="kick", seed=13, prompt="rubber band in a cave", width=0, tone=dict(bass=4, air=-3)),
    dict(instrument="snare", seed=21, prompt="boom bap snare with a dusty ring", detail="micro", timing=dict(decay=40)),
    dict(instrument="snare", seed=22, prompt="crunchy, very short", styleSeed=5, width=0.3, timing=dict(attack=20, decay=-30), tone=dict(upper_mid=-5)),
    dict(instrument="clap", seed=31, prompt="finger snap", knobs=dict(air=1.0, decay=0.8), semitones=5),
    dict(instrument="hat", seed=41, prompt="open hat, industrial", detail="filament"),
    dict(instrument="hat", seed=42, prompt="tr909 sizzly", detail="lens"),
    dict(instrument="cymbal", seed=51, prompt="crash, dark jazz", detail="bridge", tail="motion"),
    dict(instrument="cymbal", seed=52, prompt="dub techno wash", detail="lens", tail="fixed"),
    dict(instrument="cymbal", seed=53, prompt="long shimmering", detail="plain", tail="motion", dips=False),
    dict(instrument="perc", seed=61, prompt="djembe", amount=0.7),
    dict(instrument="perc", seed=62, prompt="caf\u00e9 \u92ed\u3044 b\u00eall, Madlib", suggest=1),
]
# The same with a fine-tune. It is made up, as only the arithmetic matters here.
TUNED = [
    dict(instrument="snare", seed=71, prompt=""),
    dict(instrument="snare", seed=72, prompt="dusty, lofi", tone=dict(air=-4)),
]


def fine_tune(path):
    rng = np.random.default_rng(8)
    tensors = dict(delta=0.03 * rng.standard_normal(704, dtype=np.float32), style=rng.standard_normal(64, dtype=np.float32))
    tensors["style"][0] = 3.5  # clipped only when the prompt moves the timbre
    save_file(tensors, path, metadata=dict(instrument="snare", base=MANIFEST_SHA256, method="tag-style-v1"))


def units():
    rng = np.random.default_rng([584624, 7])
    put("rng.normals", rng.standard_normal(20000))
    put("rng.uniform", rng.uniform(-np.pi, np.pi, 8))
    put("rng.sign", [rng.choice([-1, 1]) for _ in range(9)] + [rng.standard_normal()])
    put("rng.floats", np.random.default_rng(5).standard_normal(20001, dtype=np.float32))
    for n in (12, 16, 23, 7680):
        put(f"rng.torch{n}", torch.randn(n, generator=torch.Generator().manual_seed(99)))


def main(path):
    units()
    e = Engine(device="cpu", offline=True, threads=8)
    tuned = str(Path(path).with_name("snare.safetensors"))
    fine_tune(tuned)
    for i, request in enumerate(CASES + TUNED):
        if i == len(CASES):
            plain, e = e, Engine(device="cpu", offline=True, threads=8, adapter=("snare", tuned))
        tag = f"case{i}."
        d = cfg.settings(request)
        k = CLASSES.index(d["instrument"])
        p, _ = cfg.plan(d, e.reader, e.prior)
        put(tag + "z", p.z)
        put(tag + "offset", p.offset)
        put(tag + "shift", p.shift)
        put(tag + "color", np.concatenate([np.ravel(v) for v in p.effect]))
        style = None
        if d["styleSeed"] is not None:
            style = timbre.sample(e.style_net, np.array([k]), p.z[None], [d["styleSeed"]])[0]
            style = (style + p.shift).clip(-3, 3) if p.shift.any() else style
            put(tag + "style", style)
        if e.adapter:
            style = e.adapter[1]
            style = (style + p.shift).clip(-3, 3) if p.shift.any() else style
            put(tag + "timbre", style)
        fields = e.core.draw(d["instrument"], d["seed"], controls=p.z, style=style, offset=p.offset, shift=p.shift)
        put(tag + "fields", fields)
        put(tag + "synth", synth.synthesize(e.core.codec.members[k], fields[..., :50], [d["seed"]], refine=True))
        mono = e.decoder.render(d["instrument"], d["seed"], fields, d["detail"], dips=d["dips"] and k == 4)
        put(tag + "mono", mono)
        mid = p.finish(mono.copy())
        put(tag + "colored", mid)
        put(tag + "complete", continuation.guard(continuation.complete(mid, d["instrument"], d["seed"], e.finish.tail, stabilize=True)))
        wave, _ = e.finish.render(mid, d["instrument"], d["seed"], width=d["width"], hz=d["hz"], tail=d["tail"])
        put(tag + "finished", wave.T)
        marks = sculpt.Sculptor(wave, 44100, 256, pcm24=True)
        put(tag + "marks", [*marks.times, *marks.levels])
        source = wave
        if d["timing"] or d["tone"]:
            edits, _ = cfg.fine_edits(d, e_marks(marks), (len(wave) - 257) * 1000 / 44100)
            source, _ = marks.render(**edits)
            source = source * min(1.5, 0.8 / float(abs(source).max()))
        put(tag + "sculpted", source.T)
        final, _ = tuning.audition(source, d["semitones"], keep_envelope=d["keep_envelope"])
        put(tag + "final", final.T)
        print(i, ascii(request), flush=True)
    e = plain
    for i in (0, 4):
        rng = np.random.default_rng(3)
        x = torch.from_numpy(rng.standard_normal((1, 256, 52), dtype=np.float32))
        z = torch.from_numpy(rng.standard_normal((1, 77), dtype=np.float32))
        z[:, 12] = 0
        o = torch.from_numpy(rng.standard_normal((1, 704), dtype=np.float32))
        s = torch.from_numpy(rng.standard_normal((1, 64), dtype=np.float32))
        with torch.inference_mode():
            v = e.core.velocity(x, torch.tensor([0.37]), torch.tensor([i]), z, o, s)
        for name, a in dict(x=x, z=z, o=o, s=s, v=v).items():
            put(f"body{i}.{name}", a, np.float32)
    w = gguf.GGUFWriter(path, "reference")
    for name, a in out.items():
        w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def e_marks(m):
    return dict(times=sculpt.labels(sculpt.TIMES, m.times), levels=sculpt.labels(sculpt.BANDS, m.levels))


if __name__ == "__main__":
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    main(sys.argv[1])
