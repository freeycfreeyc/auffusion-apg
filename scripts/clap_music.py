"""Sensitivity check: text-audio similarity with a second CLAP, trained on music and speech (laion/larger_clap_music_and_speech).

Usage: python scripts/clap_music.py <run_id> <prompts.json>
Writes results/<run_id>/clap_music.csv (raw clips, as `clap` in clip_metrics.csv)
"""
import json, sys
from pathlib import Path
import pandas as pd, soundfile as sf, torch, torchaudio
from transformers import ClapModel, ClapProcessor
ROOT = Path(__file__).resolve().parents[1]; N = "D:/auffusion-apg-data/larger_clap_music_and_speech"
run, prompts = sys.argv[1:3]
text = {p["id"]: p["text"] for p in json.loads((ROOT / prompts).read_text(encoding="utf-8"))}
F = sorted((ROOT / "runs" / run / "wav").glob("*.wav")); dev = "cuda"
m, proc = ClapModel.from_pretrained(N).to(dev).eval(), ClapProcessor.from_pretrained(N)
unit = lambda v: torch.nn.functional.normalize(v, dim=-1); rows = []
with torch.no_grad():
    T = {p: unit(m.get_text_features(**proc(text=[text[p]], return_tensors="pt", padding=True).to(dev)))[0] for p in {f.stem.split("__")[0] for f in F}}
    for i in range(0, len(F), 16):
        w = [torchaudio.functional.resample(torch.from_numpy(sf.read(f, dtype="float32")[0]), 16000, 48000).numpy() for f in F[i:i + 16]]
        for f, v in zip(F[i:i + 16], unit(m.get_audio_features(**proc(audios=w, sampling_rate=48000, return_tensors="pt").to(dev)))):
            p, s, c = f.stem.split("__", 2); rows.append(dict(prompt_id=p, seed=int(s[1:]), cond=c, clap_music=float(v @ T[p])))
pd.DataFrame(rows).to_csv(ROOT / "results" / run / "clap_music.csv", index=False); print(len(rows))
