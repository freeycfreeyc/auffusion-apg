"""Statistics for docs/MAIN_PLAN.md. Unit = prompt (seeds averaged).

Usage: python scripts/analyze_main.py <run_id>
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / sys.argv[1]
NB, NP = 10_000, 100_000
PRIMARY = ["crest_db", "mel_std_db", "pq_norm", "clap"]
SECOND = ["lufs", "noise_floor_db", "dyn_range_db", "flatness", "clip_ratio", "mel_clip_low", "mel_clip_high", "pq", "clap_norm"]
COMP = [("cfg_w15", "cfg_w5"), ("perp_only_w15", "cfg_w15")]
COMP2 = [("cfg_w10", "cfg_w5"), ("perp_only_w10", "cfg_w10"), ("par_only_w15", "nocfg"), ("par_only_w10", "nocfg"),
         ("perp_only_w15", "nocfg"), ("perp_only_w15", "cfg_w5"), ("cfg_w5", "nocfg"), ("par_only_w15", "cfg_w15")]


def stat(x, rng):
    n = len(x)
    bs = x[rng.integers(0, n, (NB, n))].mean(1)
    s = np.concatenate([(rng.choice([-1.0, 1.0], (NP // 10, n)) * x).mean(1) for _ in range(10)])
    p = (1 + (np.abs(s) >= abs(x.mean()) - 1e-12).sum()) / (NP + 1)
    loo = (x.sum() - x) / (n - 1)
    return dict(n=n, mean=x.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), p_perm=p, median=np.median(x),
                n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()), loo_min=loo.min(), loo_max=loo.max(), dz=x.mean() / x.std(ddof=1) if x.std() > 0 else np.nan)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); q = np.empty(m); c = 0
    for k, i in enumerate(o):
        c = max(c, min(1, (m - k) * p[i])); q[i] = c
    return q


d = pd.read_csv(R / "clip_metrics.csv")
seeds = d.seed.nunique()
assert (d.groupby(["prompt_id", "cond"]).size() == seeds).all(), "missing clips"
assert d[PRIMARY].notna().all().all(), "NaN in primary metrics"
m = d.groupby(["cond", "prompt_id"])[PRIMARY + SECOND].mean()
src = pd.Series({p: ("audiocaps" if p.startswith("AC") else "study1") for p in d.prompt_id.unique()})
m.groupby("cond").mean().to_csv(R / "condition_means.csv")
rng = np.random.default_rng(0); out = []
for group in ("all", "study1", "audiocaps"):
    ids = sorted(src.index if group == "all" else src.index[src == group])
    for role, comps in (("primary", COMP), ("secondary", COMP2)):
        for a, b in comps:
            for k in PRIMARY + SECOND:
                x = (m.loc[a, k][ids] - m.loc[b, k][ids]).values
                out.append(dict(group=group, role=role if k in PRIMARY else "secondary", comparison=f"{a} - {b}", metric=k, **stat(x, rng)))
t = pd.DataFrame(out)
sel = (t.group == "all") & (t.role == "primary")
assert sel.sum() == 8
t.loc[sel, "p_holm"] = holm(t.loc[sel, "p_perm"])
t.to_csv(R / "stats.csv", index=False)
pd.set_option("display.width", 220)
print(pd.read_csv(R / "condition_means.csv").round(3).to_string())
print(t[sel].round(4).to_string())
print(t[(t.group != "all") & (t.role == "primary")].round(4).to_string())
print(t[(t.group == "all") & (t.role != "primary")].round(4).to_string())

# mechanism: mean over prompts of the per-step parallel ratio and effective gain
S = []
for f in glob.glob(str(ROOT / "runs" / sys.argv[1] / "steps" / "*.csv")):
    p, s, c = Path(f).stem.split("__", 2)
    if c in ("nocfg",):
        continue
    q = pd.read_csv(f, usecols=["call_idx", "t", "par_ratio", "eff_gain", "norm_dc"]); q["prompt_id"], q["cond"] = p, c
    S.append(q)
if S:
    pd.concat(S).groupby(["cond", "call_idx"]).mean(numeric_only=True).reset_index().to_csv(R / "step_means.csv", index=False)

v = ROOT / "results" / (sys.argv[1] + "_validation") / "clip_metrics.csv"
if v.exists():
    w = pd.read_csv(v); w = w.groupby(["cond", "prompt_id"])[["crest_db", "noise_floor_db", "dyn_range_db", "flatness", "clap", "clap_norm", "pq", "pq_norm"]].mean()
    o = []
    for c in [c for c in w.index.levels[0] if c != "ref"]:
        for k in w.columns:
            o.append(dict(distortion=c, metric=k, **stat((w.loc[c, k] - w.loc["ref", k]).values, rng)))
    o = pd.DataFrame(o); o.to_csv(R / "validation_stats.csv", index=False)
    print(o.pivot(index="distortion", columns="metric", values="mean").round(3).to_string())
