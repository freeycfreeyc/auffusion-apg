"""Paired comparisons across runs that share prompts and seeds.

Usage: python scripts/compare.py <out_name> <run,run,...> <a:b> [<a:b> ...] [--metrics m,m] [--primary k]
Holm correction covers the first k comparisons x the primary metrics. Writes results/<out_name>/stats.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ["crest_db", "mel_std_db", "pq_norm", "clap"]
EXTRA = ["lufs", "noise_floor_db", "dyn_range_db", "flatness", "pq"]


def stat(x, rng, nb=10_000, npm=100_000):
    n = len(x); bs = x[rng.integers(0, n, (nb, n))].mean(1)
    s = np.concatenate([(rng.choice([-1.0, 1.0], (npm // 10, n)) * x).mean(1) for _ in range(10)])
    loo = (x.sum() - x) / (n - 1)
    return dict(n=n, mean=x.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                p_perm=(1 + (np.abs(s) >= abs(x.mean()) - 1e-12).sum()) / (npm + 1), median=np.median(x),
                n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()), loo_min=loo.min(), loo_max=loo.max())


def holm(p):
    p = np.asarray(p); q = np.empty(len(p)); c = 0
    for k, i in enumerate(np.argsort(p)):
        c = max(c, min(1, (len(p) - k) * p[i])); q[i] = c
    return q


def load(runs):
    d = pd.concat([pd.read_csv(ROOT / "results" / r / "clip_metrics.csv") for r in runs])
    assert not d.duplicated(["prompt_id", "seed", "cond"]).any(), "condition present in two runs"
    for k in PRIMARY + EXTRA:
        d[k] = d[k] if k in d else np.nan  # ACE-Step runs have no saved mel
    assert (d.groupby(["cond", "prompt_id"]).seed.nunique() == d.seed.nunique()).all(), "seeds missing"
    return d.groupby(["cond", "prompt_id"])[PRIMARY + EXTRA].mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("runs"); ap.add_argument("comps", nargs="+"); ap.add_argument("--primary", type=int, default=0)
    ap.add_argument("--metrics", default=",".join(PRIMARY), help="primary metrics (Holm covers these)")
    a = ap.parse_args(); ALL = PRIMARY + EXTRA; PRIMARY = a.metrics.split(","); EXTRA = [k for k in ALL if k not in PRIMARY]; m = load(a.runs.split(",")); rng = np.random.default_rng(0); o = []
    for i, c in enumerate(a.comps):
        x, y = c.split(":"); D = m.loc[x] - m.loc[y]; assert D[PRIMARY].notna().all().all(), f"prompts differ: {c}"
        for k in PRIMARY + EXTRA:
            if D[k].isna().all():
                continue
            o.append(dict(a=x, b=y, metric=k, primary=i < a.primary and k in PRIMARY, **stat(D[k].values, rng)))
    t = pd.DataFrame(o)
    if a.primary:
        t.loc[t.primary, "p_holm"] = holm(t.loc[t.primary, "p_perm"])
    R = ROOT / "results" / a.out; R.mkdir(parents=True, exist_ok=True); t.to_csv(R / "stats.csv", index=False)
    means = m.groupby("cond").mean(); means.to_csv(R / "condition_means.csv"); pd.set_option("display.width", 200)
    print(means.round(3).to_string()); print(t[t.metric.isin(PRIMARY)].round(3).drop(columns=["n", "loo_min", "loo_max"]).to_string(index=False))
