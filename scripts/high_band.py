"""Exploratory: is the 4-8 kHz change in loud frames (events) or quiet frames (background)? Paired over prompts."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import stft
from compare import ROOT, stat, holm
RUN = "main48_20261227_fp16"; rows = []
for c in ("cfg_w5", "cfg_w15", "perp_only_w15"):
    for f in sorted((ROOT / "runs" / RUN / "wav").glob(f"*__{c}.wav")):
        x, sr = sf.read(f); fr, _, Z = stft(x, sr, nperseg=1024, noverlap=768); P = np.abs(Z) ** 2
        tot = P.sum(0); hi = P[fr >= 4000].sum(0); lo = P[fr < 250].sum(0)
        q20, q80 = np.percentile(tot, [20, 80]); db = lambda v: 10 * np.log10(v + 1e-12)
        L, Q = tot >= q80, tot <= q20
        ld = db(hi); flux = np.maximum(np.diff(db(P[fr >= 4000] + 1e-9), axis=1), 0).mean()
        rows.append(dict(cond=c, prompt_id=f.stem.split("__")[0], hi_loud_db=db(hi[L].mean()), hi_quiet_db=db(hi[Q].mean()),
                         hi_share_loud=db(hi[L].sum() / tot[L].sum()), hi_share_quiet=db(hi[Q].sum() / (tot[Q].sum() + 1e-12)),
                         hi_loud_minus_quiet=db(hi[L].mean()) - db(hi[Q].mean()), hi_flux=flux, lo_loud_db=db(lo[L].mean())))
m = pd.DataFrame(rows).groupby(["cond", "prompt_id"]).mean(); o = []
for a, b in (("cfg_w15", "cfg_w5"), ("perp_only_w15", "cfg_w15")):
    r = np.random.default_rng(0); t = pd.DataFrame([dict(a=a, b=b, metric=k, **stat((m.loc[a, k] - m.loc[b, k]).values, r)) for k in m]); t["p_holm"] = holm(t.p_perm); o.append(t)
o = pd.concat(o); o.to_csv(ROOT / "results" / RUN / "high_band.csv", index=False)
print(m.groupby("cond").mean().round(2).to_string()); print(o[["a", "metric", "mean", "ci_lo", "ci_hi", "median", "n_pos", "p_holm"]].round(3).to_string(index=False))
