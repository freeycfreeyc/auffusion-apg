"""K1 and L1 together (192 prompts, for reference only) and the second CLAP on L1."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); from compare import ROOT, stat  # noqa: E402
r = lambda n, f: pd.read_csv(ROOT / "results" / n / f).groupby(["cond", "prompt_id"]).mean(numeric_only=True)
o = []
for a, b in (("win0.25-1_cfg_w14", "cfg_w14"), ("win0.25-1_cfg_w7", "cfg_w7"), ("win0.25-1_cfg_w14", "cfg_w7")):
    for s, runs in (("L1", ["L1_ace_confirm"]), ("K1+L1", ["K1_ace_music", "L1_ace_confirm"])):
        for f, M in (("clip_metrics.csv", ["pq_norm", "clap"]), ("clap_music.csv", ["clap_music"])):
            d = pd.concat([r(n, f) for n in runs])
            o += [dict(a=a, b=b, set=s, metric=m, **stat((d.loc[a, m] - d.loc[b, m]).values, np.random.default_rng(0))) for m in M]
t = pd.DataFrame(o); t.to_csv(ROOT / "results/L1_compare/pooled.csv", index=False); print(t.iloc[:, :9].round(4).to_string(index=False))
