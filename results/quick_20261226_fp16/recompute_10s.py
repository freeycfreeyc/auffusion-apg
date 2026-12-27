"""Mel metrics on the first 10.00 s only (the decoded mel is 10.24 s; the last 0.24 s is silent padding)."""
import numpy as np, glob, os, wave, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "../../runs/quick_20261226_fp16")
DB = (np.log(200) - np.log(1e-5)) * 20 / np.log(10)
rows = []
for f in sorted(glob.glob(R + "/mel/*__raw.npy")):
    p, s, c, _ = os.path.basename(f).split("__"); a = np.load(f).squeeze().astype(float); b = a[:, :1000]
    rows.append(dict(prompt_id=p, seed=s, cond=c, mel_std_db_10s=np.clip(b, 0, 1).std() * DB,
                     clip_low_pct_10s=(b < 0).mean() * 100, clip_high_pct_10s=(b > 1).mean() * 100, raw_max=b.max()))
d = pd.DataFrame(rows); d.to_csv(H + "/mel_metrics_10s.csv", index=False)
o = pd.read_csv(H + "/signal_metrics.csv"); o["seed"] = "s" + o.seed.astype(str).str.lstrip("s")
d = d.merge(o[["prompt_id", "seed", "cond", "dyn_range_db", "lufs", "peak_dbfs", "noise_floor_db"]], on=["prompt_id", "seed", "cond"]); assert len(d) == 144
m = d.groupby(["cond", "prompt_id"]).mean(numeric_only=True); print(m.groupby("cond").mean().round(3).to_string())
g = np.random.default_rng(0); ix = g.integers(0, 8, (10000, 8)); out = []
for a, b in (("cfg_w15", "cfg_w5"), ("cfg_w10", "nocfg"), ("perp_only_w10", "cfg_w10"), ("perp_only_w15", "cfg_w15"), ("perp_only_w10", "nocfg"), ("par_only_w10", "nocfg")):
    for k in m.columns:
        x = (m.loc[a, k] - m.loc[b, k]).values; lo, hi = np.percentile(x[ix].mean(1), [2.5, 97.5])
        out.append((f"{a} - {b}", k, x.mean(), lo, hi, int((x > 0).sum())))
t = pd.DataFrame(out, columns="comparison metric mean_delta ci_lo ci_hi n_pos".split()); t.to_csv(H + "/stats_10s.csv", index=False); print(t.round(3).to_string())
