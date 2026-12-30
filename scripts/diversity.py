"""Experiment J: distance (1 - cosine) between the two seeds of a prompt, CLAP audio embeddings at -23 LUFS.

Usage: python scripts/diversity.py   -> results/J1_diversity/{pairs,stats}.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, torchaudio
from transformers import ClapModel, ClapProcessor
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import ROOT, stat, holm

N = "laion/clap-htsat-unfused"
clap, proc = ClapModel.from_pretrained(N).to("cuda").eval(), ClapProcessor.from_pretrained(N)
rows = []
for model, runs in (("AudioLDM 2", ["I1_aldm2_confirm2"]), ("Auffusion", ["F1_auf_confirm", "H1_auf_window"])):
    for run in runs:
        g = pd.read_csv(ROOT / "results" / run / "clip_metrics.csv").sort_values(["cond", "prompt_id", "seed"])
        E = []
        with torch.no_grad():
            for i in range(0, len(g), 32):
                w = [torchaudio.functional.resample(torch.from_numpy(
                        sf.read(ROOT / "runs" / run / "wav" / f"{r.prompt_id}__s{r.seed}__{r.cond}.wav", dtype="float32")[0] * np.float32(10 ** (r.gain_db / 20))),
                        16000, 48000).numpy() for r in g.iloc[i:i + 32].itertuples()]
                e = clap.get_audio_features(**proc(audios=w, sampling_rate=48000, return_tensors="pt").to("cuda"))
                E.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        g["e"] = list(np.concatenate(E))
        for (c, p), h in g.groupby(["cond", "prompt_id"]):
            assert list(h.seed) == [42, 123]
            rows.append(dict(model=model, cond=c, prompt_id=p, dist=1 - float(h.e.iloc[0] @ h.e.iloc[1])))
P = pd.DataFrame(rows); D = P.pivot(index="prompt_id", columns=["model", "cond"], values="dist")
C = [("AudioLDM 2", "win0.25-1_cfg_w14", "cfg_w14", 1), ("AudioLDM 2", "cfg_w14", "cfg_w3.5", 1),
     ("Auffusion", "win0.25-1_cfg_w15", "cfg_w15", 1), ("Auffusion", "cfg_w15", "cfg_w5", 1),
     ("AudioLDM 2", "win0.25-1_cfg_w14", "cfg_w7", 0), ("AudioLDM 2", "win0.4-1_cfg_w14", "cfg_w14", 0),
     ("Auffusion", "win0.4-1_cfg_w15", "cfg_w15", 0), ("Auffusion", "mid_cfg_w15", "cfg_w15", 0)]
r = np.random.default_rng(0)
S = pd.DataFrame([dict(model=m, a=a, b=b, primary=bool(k), **stat((D[m, a] - D[m, b]).dropna().values, r)) for m, a, b, k in C])
S.loc[S.primary, "p_holm"] = holm(S.loc[S.primary, "p_perm"])
R = ROOT / "results" / "J1_diversity"; R.mkdir(parents=True, exist_ok=True)
P.to_csv(R / "pairs.csv", index=False); S.to_csv(R / "stats.csv", index=False)
print(P.groupby(["model", "cond"]).dist.agg(["mean", "size"]).round(4).to_string()); print(S.round(4).to_string(index=False))
