"""K1 clips made in fp16 and again in fp32 (32 prompts, seed 42, 3 conditions): does the dtype change the scores or the contrasts?"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); from compare import ROOT, stat  # noqa: E402
C = ["cfg_w7", "cfg_w14", "win0.25-1_cfg_w14"]
r = lambda n: pd.read_csv(ROOT / "results" / n / "clip_metrics.csv").query("seed == 42 and cond in @C").set_index(["cond", "prompt_id"])
f = r("K1_ace_music_fp32ctl"); K = [f"K{i:02d}" for i in range(1, 33)]; f = f[f.index.get_level_values(1).isin(K)]; h = r("K1_ace_music").loc[f.index]
assert len(f) == 96
o = []; add = lambda what, m, x: o.append(dict(what=what, metric=m, **stat(np.asarray(x), np.random.default_rng(0))))
for m in ("pq_norm", "clap"):
    for c in C:
        add(f"fp32 - fp16: {c}", m, f.loc[c, m] - h.loc[c, m])
    for a, b in (("win0.25-1_cfg_w14", "cfg_w14"), ("win0.25-1_cfg_w14", "cfg_w7")):
        for n, d in (("fp16", h), ("fp32", f)):
            add(f"{n}: {a} - {b}", m, d.loc[a, m] - d.loc[b, m])
e = pd.DataFrame(json.loads((ROOT / "runs/K1_ace_music/meta_fp32.json").read_text())).query("control"); e["cond"] = e.key.str.split("__").str[2]
print(e.groupby("cond").rel_diff_fp16.describe().round(3).to_string())
t = pd.DataFrame(o); t.to_csv(ROOT / "results/K1_compare/fp32_check.csv", index=False); print(t[["what", "metric", "n", "mean", "ci_lo", "ci_hi", "p_perm"]].round(3).to_string(index=False))
