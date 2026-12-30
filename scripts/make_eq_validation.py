"""Shelf EQ on the cfg_w5 clips: does PQ react to tonal-balance changes of the size CFG causes? -> runs/<run>_eqval"""
import sys
from pathlib import Path
import numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
run = ROOT / "runs" / sys.argv[1]; out = ROOT / "runs" / (sys.argv[1] + "_eqval") / "wav"; out.mkdir(parents=True, exist_ok=True)


def shelf(x, sr, fc, gain, high):
    f = np.fft.rfftfreq(len(x), 1 / sr); s = 1 / (1 + (np.maximum(f, 1e-3) / fc) ** 4)  # 1 below fc, 0 above
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (gain * ((1 - s) if high else s) / 20), len(x))


n = 0
for f in sorted((run / "wav").glob("*__cfg_w5.wav")):
    x, sr = sf.read(f, dtype="float64"); pid, seed, _ = f.stem.split("__")
    D = {"ref": x, **{f"low_{g}": shelf(x, sr, 250, g, False) for g in (3, 6, 12)}, **{f"high_{g}": shelf(x, sr, 4000, g, True) for g in (-6, -3, 3, 6)}}
    for k, y in D.items():
        sf.write(out / f"{pid}__{seed}__{k}.wav", y.astype(np.float32), sr, subtype="FLOAT"); n += 1
print(n, "files")
