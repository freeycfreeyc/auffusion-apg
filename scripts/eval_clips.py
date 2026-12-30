"""Score every clip of a run: signal statistics, CLAP, Audiobox PQ (raw and at -23 LUFS).

Usage: python scripts/eval_clips.py <run_id> <prompts.json> [--limit N]
Writes results/<run_id>/clip_metrics.csv
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyloudnorm, soundfile as sf, torch, torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.signal_metrics import wav_metrics, LOG_MAX, LOG_MIN, NEPER_TO_DB  # noqa: E402

TARGET = -23.0
ap = argparse.ArgumentParser()
ap.add_argument("run_id"); ap.add_argument("prompts"); ap.add_argument("--limit", type=int)
a = ap.parse_args()
run = ROOT / "runs" / a.run_id
text = {p["id"]: p for p in json.loads((ROOT / a.prompts).read_text(encoding="utf-8"))}
files = sorted((run / "wav").glob("*.wav"))[: a.limit]
dev = "cuda" if torch.cuda.is_available() else "cpu"

rows, raw, norm = [], [], []
meter = pyloudnorm.Meter(16000)
for f in files:
    x, sr = sf.read(f, dtype="float32")
    assert sr == 16000
    pid, seed, cond = f.stem.split("__", 2)
    m = wav_metrics(x)
    L = meter.integrated_loudness(x.astype(np.float64))
    g = 10 ** ((TARGET - L) / 20) if np.isfinite(L) else 1.0  # silent clip: leave as is
    y = (x * g).astype(np.float32)
    r = dict(prompt_id=pid, type=text[pid]["type"], seed=int(seed[1:]), cond=cond, gain_db=float(20 * np.log10(g)), **m)
    mel = run / "mel" / f"{f.stem}__raw.npy"
    if mel.exists():
        b = np.load(mel).squeeze().astype(np.float64)[:, :1000]  # last 0.24 s is padding
        r.update(mel_std_db=np.clip(b, 0, 1).std() * (LOG_MAX - LOG_MIN) * NEPER_TO_DB,
                 mel_clip_low=(b < 0).mean(), mel_clip_high=(b > 1).mean())
    rows.append(r); raw.append(torch.from_numpy(x)); norm.append(torch.from_numpy(y))
bad = [f.stem for f, r in zip(files, rows) if not np.isfinite(r["lufs"])]
print(len(rows), "clips; non-finite loudness:", bad, flush=True)

from transformers import ClapModel, ClapProcessor  # noqa: E402
N = "laion/clap-htsat-unfused"
clap, proc = ClapModel.from_pretrained(N).to(dev).eval(), ClapProcessor.from_pretrained(N)
unit = lambda v: torch.nn.functional.normalize(v, dim=-1)
t0 = time.time()
with torch.no_grad():
    T = {}
    for p in {r["prompt_id"] for r in rows}:
        T[p] = unit(clap.get_text_features(**proc(text=[text[p]["text"]], return_tensors="pt", padding=True).to(dev)))[0]
    for name, wavs in (("clap", raw), ("clap_norm", norm)):
        for i in range(0, len(wavs), 16):
            w = [torchaudio.functional.resample(v, 16000, 48000).numpy() for v in wavs[i:i + 16]]
            e = unit(clap.get_audio_features(**proc(audios=w, sampling_rate=48000, return_tensors="pt").to(dev)))
            for r, v in zip(rows[i:i + 16], e):
                r[name] = float(v @ T[r["prompt_id"]])
print("CLAP", round(time.time() - t0), "s", flush=True)
del clap; torch.cuda.empty_cache()

from audiobox_aesthetics.infer import initialize_predictor  # noqa: E402
P = initialize_predictor(); t0 = time.time()
for name, wavs in (("pq", raw), ("pq_norm", norm)):
    for i in range(0, len(wavs), 16):
        o = P.forward([{"path": v[None], "sample_rate": 16000} for v in wavs[i:i + 16]])
        for r, v in zip(rows[i:i + 16], o):
            r[name] = v["PQ"]
print("PQ", round(time.time() - t0), "s", flush=True)
out = ROOT / "results" / a.run_id; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / ("clip_metrics.csv" if not a.limit else "clip_metrics_test.csv"), index=False)
