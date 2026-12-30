"""How much of the signal change caused by CFG is explained by the parallel component (prompt bootstrap)."""
import sys, numpy as np
sys.path.insert(0, "scripts")
from compare import load
m = load(["main48_20261227_fp16"]); g = np.random.default_rng(0)
for k in ("crest_db", "mel_std_db", "lufs", "pq_norm", "clap"):
    v = {c: m.loc[c, k].values for c in ("nocfg", "cfg_w5", "cfg_w15", "perp_only_w15", "par_only_w15")}
    ix = g.integers(0, 48, (10000, 48))
    for name, a, b in (("removed: (cfg15-perp15)/(cfg15-cfg5)", v["cfg_w15"] - v["perp_only_w15"], v["cfg_w15"] - v["cfg_w5"]),
                       ("perp alone: (perp15-nocfg)/(cfg15-nocfg)", v["perp_only_w15"] - v["nocfg"], v["cfg_w15"] - v["nocfg"]),
                       ("par alone: (par15-nocfg)/(cfg15-nocfg)", v["par_only_w15"] - v["nocfg"], v["cfg_w15"] - v["nocfg"])):
        r = a[ix].mean(1) / b[ix].mean(1)
        print(f"{k:11s} {name:42s} {a.mean() / b.mean():6.2f} [{np.percentile(r, 2.5):.2f}, {np.percentile(r, 97.5):.2f}]")
