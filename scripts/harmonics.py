"""Exploratory: harmonic structure of pitched frames (autocorrelation F0, HNR, level of harmonics 1-8). Paired over prompts."""
import sys; sys.path.insert(0, "scripts")
import json
import numpy as np, pandas as pd, soundfile as sf
from compare import ROOT, stat, holm
SR, N, H, NF = 16000, 1024, 320, 8192
W = np.hanning(N); AW = np.fft.irfft(np.abs(np.fft.rfft(W, 2 * N)) ** 2)[:N]; AW /= AW[0]
LO, HI = SR // 1000, SR // 80  # F0 80-1000 Hz
FR = np.fft.rfftfreq(NF, 1 / SR)


def analyse(x):
    ix = np.arange(0, len(x) - N, H)[:, None] + np.arange(N); F = x[ix]; F = (F - F.mean(1, keepdims=True)) * W
    e = (F ** 2).sum(1); ok = e > max(e.max() * 1e-4, 1e-8)
    ac = np.fft.irfft(np.abs(np.fft.rfft(F, 2 * N)) ** 2, axis=1)[:, :N]; ac = ac / (ac[:, :1] + 1e-12) / AW
    seg = ac[:, LO - 1:HI + 2]; pk = (seg[:, 1:-1] >= seg[:, :-2]) & (seg[:, 1:-1] > seg[:, 2:]); v = np.where(pk, seg[:, 1:-1], 0)
    mx = v.max(1); lag = (v >= .93 * mx[:, None]).argmax(1) + LO; r = np.clip(ac[np.arange(len(ac)), lag], 1e-3, .9999)
    voiced = ok & (r > .8); out = dict(voiced=voiced.mean())
    if voiced.sum() < 10:
        return out
    P = np.abs(np.fft.rfft(F[voiced], NF)) ** 2; f0 = SR / lag[voiced]; K = np.arange(1, 9); A = np.full((len(f0), 8), np.nan)
    for i, f in enumerate(f0):
        for k in K:
            if k * f * 1.03 < 7800:
                A[i, k - 1] = P[i, (FR > k * f * .97) & (FR < k * f * 1.03)].max()
    with np.errstate(all="ignore"):
        D = 10 * np.log10(A / np.nansum(A, axis=1, keepdims=True) + 1e-8)
        out.update(f0=np.median(f0), hnr=np.median(10 * np.log10(r[voiced] / (1 - r[voiced]))), **{f"h{k}": np.nanmean(D[:, k - 1]) for k in K})
        out["upper_minus_h1"] = np.nanmean(10 * np.log10(np.nansum(A[:, 3:], 1) / A[:, 0] + 1e-8))
    return out


if __name__ == "__main__":
    t = np.arange(SR * 2) / SR; rng = np.random.default_rng(0)
    for f0, tilt, snr in ((150, -6, 20), (150, -3, 20), (440, -6, 10)):
        s = sum(10 ** (tilt * np.log2(k) / 20) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 9)); n = rng.standard_normal(len(t)); n *= s.std() / n.std() * 10 ** (-snr / 20)
        o = analyse(s + n); print("synthetic", f0, tilt, snr, "->", {k: round(float(v), 1) for k, v in o.items() if k in ("f0", "hnr", "h1", "h2", "h4", "h8", "voiced")})
    RUN = "main48_20261227_fp16"; rows = []
    for c in ("cfg_w5", "cfg_w15", "perp_only_w15"):
        for f in sorted((ROOT / "runs" / RUN / "wav").glob(f"*__{c}.wav")):
            p, s, _ = f.stem.split("__", 2); rows.append(dict(cond=c, prompt_id=p, seed=s, **analyse(sf.read(f)[0])))
    d = pd.DataFrame(rows); d.to_csv(ROOT / "results" / RUN / "harmonics_clips.csv", index=False); o = []
    print(d.groupby("cond").voiced.mean().round(3).to_dict())
    for a, b in (("cfg_w15", "cfg_w5"), ("perp_only_w15", "cfg_w15")):
        A, B = (d[d.cond == c].set_index(["prompt_id", "seed"]).drop(columns="cond") for c in (a, b))
        g = (A.voiced > .15) & (B.voiced > .15) & (np.abs(np.log2(A.f0 / B.f0)) < .5)  # pitched in both, same pitch region
        D = (A - B)[g].groupby("prompt_id").mean(); r = np.random.default_rng(0); print(a, b, "clips", int(g.sum()), "prompts", len(D), sorted(D.index))
        T = pd.DataFrame([dict(a=a, b=b, metric=k, **stat(D[k].dropna().values, r)) for k in ("hnr", "upper_minus_h1", *[f"h{k}" for k in range(1, 9)])]); T["p_holm"] = holm(T.p_perm); o.append(T)
    o = pd.concat(o); o.to_csv(ROOT / "results" / RUN / "harmonics.csv", index=False); print(o[["a", "metric", "n", "mean", "ci_lo", "ci_hi", "median", "n_pos", "p_holm"]].round(2).to_string(index=False))
    P = {p["id"]: p["text"] for p in json.load(open(ROOT / "prompts/main48.json", encoding="utf-8"))}; print([P[i] for i in sorted(D.index)])
