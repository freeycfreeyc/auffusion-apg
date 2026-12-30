"""Apply known distortions to the cfg_w5 clips so that every metric can be checked against a known cause."""
import sys
from pathlib import Path
import numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
run = ROOT / "runs" / sys.argv[1]
out = ROOT / "runs" / (sys.argv[1] + "_validation") / "wav"
out.mkdir(parents=True, exist_ok=True)


def tanh(x, k):
    p = np.abs(x).max() + 1e-12
    return np.tanh(k * x / p) / np.tanh(k) * p


def noise(x, snr, rng):
    n = rng.standard_normal(len(x))
    return x + n * np.sqrt((x ** 2).mean() / 10 ** (snr / 10))


def clip(x, th):
    p = np.abs(x).max() * th
    return np.clip(x, -p, p)


n = 0
for f in sorted((run / "wav").glob("*__cfg_w5.wav")):
    x, sr = sf.read(f, dtype="float64")
    pid, seed, _ = f.stem.split("__")
    rng = np.random.default_rng(int(seed[1:]))  # same noise for all prompts of a seed
    D = {"ref": x, "gain_-6": x * 10 ** (-6 / 20), "gain_6": x * 10 ** (6 / 20)}
    D.update({f"tanh_{k}": tanh(x, k) for k in (2, 4, 8)})
    D.update({f"noise_{s}": noise(x, s, rng) for s in (30, 20, 10)})
    D.update({f"clip_{t}": clip(x, t) for t in (0.5, 0.25)})
    for k, y in D.items():
        sf.write(out / f"{pid}__{seed}__{k}.wav", y.astype(np.float32), sr, subtype="FLOAT")
        n += 1
print(n, "files")
