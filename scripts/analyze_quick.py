"""Analyse a quick run: metrics CSV, paired bootstrap stats, figures, listening copies.

Usage: python scripts/analyze_quick.py --run_id <run_id>
Outputs (results/<run_id>/): signal_metrics.csv, step_summary.csv, stats.csv, figs/*.png|pdf, listen/*.wav
Every number in the figures comes from these CSVs.
"""
import argparse
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyloudnorm  # noqa: E402
import soundfile as sf  # noqa: E402

from common import ROOT  # noqa: E402
from src.signal_metrics import SR, mel_metrics, wav_metrics  # noqa: E402

# palette: references/palette.md of the dataviz skill (light surface)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_RAMP = {"cfg_w3": "#84b9f3", "cfg_w7.5": "#257de0", "cfg_w15": "#0f4a96"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

CORE = ["mel_std_db", "clip_low_ratio", "clip_high_ratio", "dyn_range_db", "noise_floor_db", "peak_dbfs"]
LABELS = {
    "mel_std_db": "mel spread (std, dB)",
    "clip_low_ratio": "mel below floor before clamp (fraction)",
    "clip_high_ratio": "mel above ceiling before clamp (fraction)",
    "dyn_range_db": "dynamic range P95-P5 (dB)",
    "noise_floor_db": "noise floor P10 frame level (dB)",
    "peak_dbfs": "peak (dBFS)",
}


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def parse_key(stem):
    pid, seed, cond = stem.split("__")
    return pid, int(seed[1:]), cond


def cond_w(cond):
    if cond == "nocfg":
        return 1.0
    return float(cond.split("_w")[1].split("_")[0])


def bootstrap_ci(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compute_metrics(run_dir, prompts):
    rows = []
    ptype = {p["id"]: p["type"] for p in prompts}
    for wav_path in sorted((run_dir / "wav").glob("*.wav")):
        pid, seed, cond = parse_key(wav_path.stem)
        x, sr = sf.read(wav_path, dtype="float32")
        assert sr == SR
        raw = np.load(run_dir / "mel" / f"{wav_path.stem}__raw.npy")
        row = {"key": wav_path.stem, "prompt_id": pid, "type": ptype.get(pid, "?"), "seed": seed,
               "cond": cond, "w": cond_w(cond), "mode": "nocfg" if cond == "nocfg" else cond.rsplit("_w", 1)[0]}
        row.update(wav_metrics(x))
        row.update(mel_metrics(raw))
        rows.append(row)
    return pd.DataFrame(rows)


def step_summary(run_dir):
    frames = []
    for p in sorted((run_dir / "steps").glob("*.csv")):
        df = pd.read_csv(p)
        if "c" not in df.columns:
            continue
        pid, seed, cond = parse_key(p.stem)
        df["cond"], df["prompt_id"], df["seed"] = cond, pid, seed
        frames.append(df)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    allsteps = pd.concat(frames, ignore_index=True)
    def q25(s):
        return s.quantile(0.25)

    def q75(s):
        return s.quantile(0.75)

    summ = (allsteps.groupby(["cond", "call_idx", "t"])
            [["c", "cos", "par_ratio", "eff_gain", "norm_diff_raw", "norm_dc"]]
            .agg(["median", q25, q75]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return allsteps, summ.reset_index()


def paired_stats(df, pairs, metrics):
    per_prompt = df.groupby(["prompt_id", "cond"])[metrics].mean().reset_index()
    out = []
    for a, b in pairs:  # delta = a - b
        A = per_prompt[per_prompt.cond == a].set_index("prompt_id")
        B = per_prompt[per_prompt.cond == b].set_index("prompt_id")
        common = A.index.intersection(B.index)
        if len(common) < 2:
            continue
        for m in metrics:
            d = (A.loc[common, m] - B.loc[common, m]).values
            mean, lo, hi = bootstrap_ci(d)
            out.append({"comparison": f"{a} - {b}", "metric": m, "mean_delta": mean,
                        "ci_lo": lo, "ci_hi": hi, "n_prompts": len(common),
                        "ci_excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(out)


def fig_trend(df, figdir):
    per_prompt = df.groupby(["prompt_id", "cond", "mode", "w"])[CORE].mean().reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, m in zip(axes.flat, CORE):
        style(ax)
        cfg = per_prompt[per_prompt["mode"].isin(["cfg", "nocfg"])]
        ws = sorted(cfg.w.unique())
        stats = [bootstrap_ci(cfg[cfg.w == w][m]) for w in ws]
        mean = [s[0] for s in stats]
        ax.fill_between(ws, [s[1] for s in stats], [s[2] for s in stats], color=BLUE, alpha=0.15, linewidth=0)
        ax.plot(ws, mean, color=BLUE, linewidth=2, marker="o", markersize=6, label="CFG")
        for mode, color, marker, lab in (("perp_only", ORANGE, "s", "APG (projection only)"),
                                         ("par_only", AQUA, "^", "parallel only")):
            sub = per_prompt[per_prompt["mode"] == mode]
            for w in sorted(sub.w.unique()):
                mu, lo, hi = bootstrap_ci(sub[sub.w == w][m])
                ax.errorbar([w], [mu], yerr=[[mu - lo], [hi - mu]], color=color, marker=marker,
                            markersize=8, capsize=3, linewidth=2, linestyle="none",
                            label=lab if w == sorted(sub.w.unique())[0] else None,
                            markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(LABELS[m], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("guidance scale w", fontsize=9, color=INK2)
        ax.set_xticks(ws)
        ax.set_xticklabels([f"{w:g}" for w in ws])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=3)
    n = df.prompt_id.nunique()
    fig.suptitle(f"Signal statistics vs guidance scale (mean over {n} prompts, seed-averaged; band/bars = 95% bootstrap CI)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"F_trend.{ext}", dpi=200)
    plt.close(fig)


def fig_steps(allsteps, figdir):
    if allsteps.empty:
        return
    conds = [c for c in ("cfg_w5", "cfg_w7.5", "cfg_w10", "cfg_w15") if c in allsteps.cond.unique()]
    colors = {"cfg_w5": "#84b9f3", "cfg_w7.5": "#519ced", "cfg_w10": "#2370cd", "cfg_w15": "#0f4a96"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, m, title in zip(axes, ("c", "par_ratio", "norm_diff_raw"),
                            ("c = <dD, D_c> / <D_c, D_c>  (gain per unit w)",
                             "parallel share  |dD_par| / |dD|",
                             "|dD| = |D_c - D_u|")):
        style(ax)
        for c in conds:
            g = allsteps[allsteps.cond == c].groupby("call_idx")[m]
            med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
            ax.fill_between(med.index, q1, q3, color=colors[c], alpha=0.15, linewidth=0)
            ax.plot(med.index, med.values, color=colors[c], linewidth=2, label=c)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("model call (0 = pure noise, 100 = final)", fontsize=9, color=INK2)
    axes[0].axhline(0, color=AXIS, linewidth=1)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Inside CFG: how much of the guidance update is a pure gain (median, band = IQR across samples)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"F_steps.{ext}", dpi=200)
    plt.close(fig)


def fig_mel_grid(run_dir, prompts, figdir, seed):
    cols = [c for c in ("nocfg", "cfg_w5", "cfg_w10", "cfg_w15", "perp_only_w10", "perp_only_w15", "par_only_w10")
            if any((run_dir / "mel").glob(f"*__{c}__raw.npy"))]
    by_type = {}
    for p in prompts:
        by_type.setdefault(p["type"], p)
    rows = list(by_type.values())
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols), 1.5 * len(rows) + 0.6), squeeze=False)
    im = None
    for i, p in enumerate(rows):
        for j, c in enumerate(cols):
            ax = axes[i][j]
            path = run_dir / "mel" / f"{p['id']}__s{seed}__{c}__raw.npy"
            ax.set_xticks([])
            ax.set_yticks([])
            if path.exists():
                im = ax.imshow(np.clip(np.load(path), 0, 1), origin="lower", aspect="auto",
                               vmin=0, vmax=1, cmap="magma", interpolation="nearest")
            if i == 0:
                ax.set_title(c, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(p["type"], fontsize=8, color=INK2)
    if im is not None:
        cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
        cb.set_label("normalized log-mel (0 = floor 1e-5, 1 = ceiling 200)", fontsize=8, color=INK2)
    fig.suptitle(f"Generated mel spectrograms, same initial noise per row (seed {seed}); fixed color range",
                 fontsize=11, color=INK, x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"F_mel_grid.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_hist(run_dir, df, figdir):
    series = [("cfg_w3", BLUE_RAMP["cfg_w3"], "-"), ("cfg_w7.5", BLUE_RAMP["cfg_w7.5"], "-"),
              ("cfg_w15", BLUE_RAMP["cfg_w15"], "-"), ("perp_only_w15", ORANGE, "--")]
    rng = np.random.default_rng(0)
    bins = np.linspace(-0.3, 1.3, 161)
    fig, ax = plt.subplots(figsize=(8, 4))
    style(ax)
    for c, color, ls in series:
        keys = df[df.cond == c].key.tolist()
        if not keys:
            continue
        vals = []
        for k in keys:
            raw = np.load(run_dir / "mel" / f"{k}__raw.npy").ravel()
            vals.append(rng.choice(raw, size=min(20000, raw.size), replace=False))
        h, e = np.histogram(np.concatenate(vals), bins=bins, density=True)
        ax.plot((e[:-1] + e[1:]) / 2, h, color=color, linewidth=2, linestyle=ls, label=c)
    for x in (0, 1):
        ax.axvline(x, color=INK2, linewidth=1, linestyle=":")
    ax.text(0, ax.get_ylim()[1] * 0.95, " clamp floor", fontsize=8, color=INK2, va="top")
    ax.text(1, ax.get_ylim()[1] * 0.95, " clamp ceiling", fontsize=8, color=INK2, va="top")
    ax.set_yscale("log")
    ax.set_xlabel("decoded mel value before clamp (normalized)", fontsize=9, color=INK2)
    ax.set_ylabel("density (log)", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Distribution of decoded mel values (20k values per sample, seed 0)", fontsize=11,
                 color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"F_mel_hist.{ext}", dpi=200)
    plt.close(fig)


def listen_copies(run_dir, prompts, outdir, seed):
    outdir.mkdir(parents=True, exist_ok=True)
    meter = pyloudnorm.Meter(SR)
    by_type = {}
    for p in prompts:
        by_type.setdefault(p["type"], p)
    for p in by_type.values():
        for c in ("nocfg", "cfg_w5", "cfg_w10", "cfg_w15", "perp_only_w10", "perp_only_w15"):
            src = run_dir / "wav" / f"{p['id']}__s{seed}__{c}.wav"
            if not src.exists():
                continue
            x, _ = sf.read(src, dtype="float64")
            name = f"{p['type']}__{p['id']}__{c}"
            sf.write(outdir / f"{name}.wav", x, SR, subtype="PCM_16")
            try:
                y = pyloudnorm.normalize.loudness(x, meter.integrated_loudness(x), -23.0)
                y = np.clip(y, -1, 1)
                sf.write(outdir / f"{name}_lufs-23.wav", y, SR, subtype="PCM_16")
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", required=True)
    args = ap.parse_args()
    run_dir = ROOT / "runs" / args.run_id
    meta = json.loads((run_dir / "meta.json").read_text())
    prompts = json.loads((ROOT / meta["config"]["prompts"]).read_text())
    prompts = [p for p in prompts if p["id"] in meta["config"]["prompt_ids"]]
    seed0 = meta["config"]["seeds"][0]

    res = ROOT / "results" / args.run_id
    figdir = res / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(run_dir / "meta.json", res / "meta.json")

    df = compute_metrics(run_dir, prompts)
    df.to_csv(res / "signal_metrics.csv", index=False)
    print(f"metrics: {len(df)} samples")

    allsteps, summ = step_summary(run_dir)
    if not summ.empty:
        summ.to_csv(res / "step_summary.csv", index=False)

    metrics = CORE + ["mel_std", "rms_dbfs", "lufs", "crest_db", "centroid_hz", "flatness"] + \
        [c for c in df.columns if c.startswith("band_db_")]
    pairs = [("cfg_w15", "cfg_w5"), ("cfg_w10", "cfg_w5"), ("cfg_w7.5", "cfg_w5"),
             ("perp_only_w10", "cfg_w10"), ("perp_only_w15", "cfg_w15"), ("par_only_w10", "cfg_w10"),
             ("par_only_w10", "nocfg")]
    stats = paired_stats(df, pairs, metrics)
    stats.to_csv(res / "stats.csv", index=False)

    means = df.groupby("cond")[metrics].mean()
    means.to_csv(res / "condition_means.csv")

    fig_trend(df, figdir)
    fig_steps(allsteps, figdir)
    fig_mel_grid(run_dir, prompts, figdir, seed0)
    fig_hist(run_dir, df, figdir)
    listen_copies(run_dir, prompts, res / "listen", seed0)

    show = stats[stats.metric.isin(CORE)]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(show.round(4).to_string(index=False))
    print(f"-> {res}")


if __name__ == "__main__":
    main()
