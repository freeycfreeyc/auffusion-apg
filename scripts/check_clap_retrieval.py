"""Does a CLAP checkpoint tell matching captions from wrong ones on our clips? (96 clips, one condition; chance: top-1 0.01, mean rank 48.5)"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio, transformers
from transformers import ClapModel, ClapProcessor
R = Path(__file__).resolve().parents[1]; P = json.loads((R / "prompts/music96.json").read_text(encoding="utf-8")); print("transformers", transformers.__version__)
unit = lambda v: torch.nn.functional.normalize(v, dim=-1)
W = [torchaudio.functional.resample(torch.from_numpy(sf.read(R / f"runs/K1_ace_music/wav/{p['id']}__s42__cfg_w7.wav", dtype="float32")[0]), 16000, 48000).numpy() for p in P]
for N in sys.argv[1:]:
    m, info = ClapModel.from_pretrained(N, output_loading_info=True); m.eval(); pr = ClapProcessor.from_pretrained(N)
    print(N, {k: len(v) for k, v in info.items()}, [*info["missing_keys"]][:4])
    with torch.no_grad():
        t = torch.cat([unit(m.get_text_features(**pr(text=[p["text"]], return_tensors="pt", padding=True))) for p in P])
        a = torch.cat([unit(m.get_audio_features(**pr(audios=W[i:i + 8], sampling_rate=48000, return_tensors="pt"))) for i in range(0, 96, 8)])
    s = (a @ t.T).numpy(); r = (s > np.diag(s)[:, None]).sum(1)
    print("match", s.diagonal().mean().round(4), "mismatch", s[~np.eye(96, dtype=bool)].mean().round(4), "top1", (r == 0).mean().round(3), "mean rank", r.mean().round(1), "text-text cos", float((t @ t.T).mean()), "audio-audio", float((a @ a.T).mean()))
