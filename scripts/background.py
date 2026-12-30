"""Does removing the parallel component raise quiet passages only where the text implies a background?"""
import sys, json; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from compare import ROOT, stat
R = ROOT / "results/main48_20261227_fp16"; m = pd.read_csv(R / "clip_metrics.csv").groupby(["cond", "prompt_id"])[["noise_floor_db", "pq_norm", "band_db_4000_8000"]].mean()
G = json.load(open(ROOT / "prompts/background_groups.json")); assert len(G["with"] + G["without"]) == len(set(G["with"] + G["without"])) == 48
rng = np.random.default_rng(0); o = []
for k in m:
    d = m.loc["perp_only_w15", k] - m.loc["cfg_w15", k]; a, b = d[G["with"]].values, d[G["without"]].values
    for g, v in (("with", a), ("without", b)):
        o.append(dict(metric=k, group=g, **stat(v, rng)))
    z = d.values; na = len(a); s = np.array([(lambda p: p[:na].mean() - p[na:].mean())(rng.permutation(z)) for _ in range(20000)]); x = a.mean() - b.mean()
    bs = rng.choice(a, (10000, na)).mean(1) - rng.choice(b, (10000, len(b))).mean(1)
    o.append(dict(metric=k, group="with-without", n=48, mean=x, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p_perm=(1 + (abs(s) >= abs(x)).sum()) / 20001))
o = pd.DataFrame(o); o.to_csv(R / "background_groups.csv", index=False); print(o[["metric", "group", "n", "mean", "ci_lo", "ci_hi", "median", "n_pos", "p_perm"]].round(3).to_string(index=False))
c = m.noise_floor_db.unstack(0); print(pd.DataFrame({g: c.loc[G[g], ["nocfg", "cfg_w5", "cfg_w15", "perp_only_w15"]].mean() for g in ("with", "without")}).round(1))
