"""Average tonal balance (1/3-octave share of each clip's energy) of three conditions, and paired differences."""
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]; RUN = "main48_20261227_fp16"
C = ["cfg_w5", "cfg_w15", "perp_only_w15"]
FC = 1000 * 2.0 ** (np.arange(-10, 10) / 3)            # ~100 Hz to 8 kHz; the last band stops at Nyquist
rows = []
for c in C:
    for f in sorted((ROOT / "runs" / RUN / "wav").glob(f"*__{c}.wav")):
        x, sr = sf.read(f); fr, p = welch(x, sr, nperseg=4096); p = p / (p.sum() + 1e-20)
        b = [10 * np.log10(p[(fr >= k * 2 ** (-1 / 6)) & (fr < k * 2 ** (1 / 6))].sum() + 1e-8) for k in FC]
        rows.append([c, f.stem.split("__")[0], *b])
d = pd.DataFrame(rows, columns=["cond", "prompt_id", *FC]).groupby(["cond", "prompt_id"]).mean()
assert len(d) == 3 * 48
rng = np.random.default_rng(0); ix = rng.integers(0, 48, (10000, 48))
def diff(a, b):
    D = (d.loc[a] - d.loc[b]).values; bs = D[ix].mean(1)
    return D.mean(0), *np.percentile(bs, [2.5, 97.5], axis=0)
A, B = diff("cfg_w15", "cfg_w5"), diff("perp_only_w15", "cfg_w15")
out = pd.DataFrame({"fc_hz": FC, **{c: d.loc[c].mean().values for c in C}})
for n, v in (("cfg15_minus_cfg5", A), ("perp15_minus_cfg15", B)):
    out[n], out[n + "_lo"], out[n + "_hi"] = v
out.to_csv(ROOT / "results" / RUN / "eq_third_octave.csv", index=False); print(out.round(2).to_string(index=False))

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11, "text.color": "#191919",
                     "axes.edgecolor": "#bbbbbb", "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666"})
fig, ax = plt.subplots(2, 1, figsize=(10, 9.4), sharex=True)
S = [("cfg_w5", "CFG 5", "#257de0"), ("cfg_w15", "CFG 15", "#f47230"), ("perp_only_w15", "CFG 15에서 평행 성분 제거", "#00b894")]
for c, n, k in S:
    ax[0].plot(FC, out[c], color=k, lw=2, marker="o", ms=5, mec="white", mew=1, label=n)
ax[0].set_title("평균 음역대 균형", loc="left", fontweight="bold"); ax[0].set_ylabel("전체 에너지 중 비중 (dB)")
ax[0].legend(frameon=False, loc="lower right")
for v, n, k in ((A, "CFG를 5에서 15로 올렸을 때", "#f47230"), (B, "CFG 15에서 평행 성분을 뺐을 때", "#00b894")):
    ax[1].fill_between(FC, v[1], v[2], color=k, alpha=.18, lw=0); ax[1].plot(FC, v[0], color=k, lw=2, marker="o", ms=5, mec="white", mew=1, label=n)
ax[1].axhline(0, color="#666666", lw=1); ax[1].set_title("변화량 (0보다 위면 그 음역대의 비중이 커짐)", loc="left", fontweight="bold")
ax[1].set_ylabel("비중의 변화 (dB)"); ax[1].legend(frameon=False, loc="upper right")
ax[1].set_xscale("log"); T = [100, 250, 500, 1000, 2000, 4000, 8000]; ax[1].set_xticks(T, ["100", "250", "500", "1k", "2k", "4k", "8k"]); ax[1].minorticks_off()
ax[1].set_xlabel("주파수 (Hz)   왼쪽이 저음, 오른쪽이 고음")
for a in ax:
    a.grid(axis="y", color="#ebebeb"); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
fig.text(.01, .008, "Auffusion, 프롬프트 48개 × 시드 2개의 평균. 소리마다 전체 에너지를 1로 맞춘 뒤 1/3 옥타브로 나눔. 아래 그림의 옅은 띠는 95% 신뢰구간.", color="#666666", fontsize=9)
fig.tight_layout(rect=(0, .025, 1, 1)); fig.savefig(ROOT / "results" / "figures" / "eq_change.png", dpi=150)
