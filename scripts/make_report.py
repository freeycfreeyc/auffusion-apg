"""Build docs/REPORT_EN.md. Every number in the tables, and every {..} number in the text, is read from results/*.csv."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
f = lambda v, d=2: f"{v:+.{d}f}".replace("-", "\u2212")
rd = lambda n: pd.read_csv(R / n)
M = rd("main48_20261227_fp16/stats.csv"); M = M[M.group == "all"].copy(); M[["a", "b"]] = M.comparison.str.split(" - ", expand=True)
import json
FX = [x for n in ("K1_ace_music", "L1_ace_confirm") for x in json.loads((R / n / "regenerated_fp32.json").read_text())]
S = {"main": M, **{k: rd(f"{k}_compare/stats.csv") for k in ("A1", "A3", "B", "C1", "C2", "D1", "E1", "F1", "G1", "H1", "I1", "K1", "L1") if (R / f"{k}_compare/stats.csv").exists()}}
K = [("crest_db", 2), ("mel_std_db", 2), ("pq_norm", 3), ("clap", 3)]


def g(s, a, b, m):
    t = S[s]; t = t[(t.a == a) & (t.b == b) & (t.metric == m)]; assert len(t) == 1, (s, a, b, m, len(t)); return t.iloc[0]


def ci(s, a, b, m, d=2):
    r = g(s, a, b, m); return f"{f(r['mean'], d)} [{f(r.ci_lo, d)}, {f(r.ci_hi, d)}]"


def cell(s, a, b, m, d):
    r = g(s, a, b, m); return ci(s, a, b, m, d) + ("\\*" if pd.notna(r.get("p_holm")) and r.p_holm < .05 else "")


def table(rows):
    h = "| | Crest factor (dB) | Mel SD (dB) | PQ | CLAP |\n|---|---|---|---|---|\n"
    return h + "\n".join("| " + n + " | " + " | ".join(cell(s, a, b, m, d) for m, d in K) + " |" for n, s, a, b in rows)


C, P = "cfg_w15", "perp_only_w15"; W14, W7 = "win0.25-1_cfg_w14", "win0.25-1_cfg_w7"
cm = rd("main48_20261227_fp16/condition_means.csv").set_index("cond"); c1 = rd("C1_compare/condition_means.csv").set_index("cond")
means = lambda t, L: "| Condition | Crest factor (dB) | Mel SD (dB) | PQ | CLAP | LUFS |\n|---|---|---|---|---|---|\n" + "\n".join(
    f"| {n} | {t.crest_db[c]:.1f} | {t.mel_std_db[c]:.1f} | {t.pq_norm[c]:.2f} | {t.clap[c]:.3f} | {t.lufs[c]:.1f} |".replace("-", "\u2212") for n, c in L)
v = rd("main48_20261227_fp16/validation_stats.csv"); v = v[v.metric == "pq_norm"].set_index("distortion"); q = rd("main48_20261227_fp16_eqval/stats.csv"); q = q[q.metric == "pq_norm"].set_index("eq")
vr = lambda n, t, L: f"| {n} | " + ", ".join(f(t["mean"][k], 3) for k in L) + " |"
J = rd("J1_diversity/stats.csv")


def dv(m, a, b):
    r = J[(J.model == m) & (J.a == a) & (J.b == b)].iloc[0]
    return f"{f(r['mean'], 3)} [{f(r.ci_lo, 3)}, {f(r.ci_hi, 3)}]" + ("\\*" if r.p_holm < .05 else "")


fp = rd("K1_compare/fp32_check.csv").set_index(["what", "metric"])["mean"]; ka = rd("K1_compare/condition_means.csv").set_index("cond")
bh = rd("C1_compare/band_hypotheses.csv")
c2 = "" if "C2" not in S else f"""
The two strongest repairs were then tried on AudioLDM 2 at w = 14, compared with CFG 14 (\\* Holm-adjusted p < 0.05):

{table([("CFG rescale 0.7", "C2", "resc0.7_w14", "cfg_w14"), ("Guidance in the middle half only", "C2", "mid_cfg_w14", "cfg_w14")])}
"""
T = f"""# Does the Parallel Component of Classifier-Free Guidance Cause Oversaturation in Text-to-Audio Diffusion?

Wonseok Kim, Chonnam National University. Technical report, December 2026.

## Summary

Adaptive Projected Guidance (APG) splits the classifier-free guidance (CFG) update into a part parallel to the model's prediction and a part orthogonal to it. In image generation, the parallel part was identified as the main source of oversaturation, and removing it was reported to fix the problem. We tested this in two text-to-audio models, Auffusion and AudioLDM 2, on 48 prompts, and ran confirmation tests on up to 192 further prompts. We then repeated the main comparisons in a music model, ACE-Step 1.5, on 192 music prompts.

- Removing the parallel component gave no evidence of better quality or text alignment in Auffusion or AudioLDM 2. In Auffusion at w = 15 the change in production quality (PQ) was {ci("main", P, C, "pq_norm", 3)} and in CLAP {ci("main", P, C, "clap", 3)}.
- It did change the signal, but not in the same direction in both models. Crest factor rose in Auffusion ({ci("main", P, C, "crest_db")} dB) and fell in AudioLDM 2 ({ci("C1", "perp_only_w14", "cfg_w14", "crest_db")} dB at w = 14).
- Text alignment came almost entirely from the orthogonal component in both models.
- Methods that also shrink the orthogonal component undid more of the signal change in Auffusion, but there we found no evidence that they beat simply using a lower guidance scale.
- In AudioLDM 2, applying guidance only in the middle half of the steps improved both scores. On 96 new prompts, with the test fixed in advance, PQ rose by {ci("E1", "mid_cfg_w14", "cfg_w7", "pq_norm", 3)} and CLAP by {ci("E1", "mid_cfg_w14", "cfg_w7", "clap", 3)} over CFG 7, which has a similar average scale. The same test in Auffusion did not confirm a gain. The method is from earlier work on images.
- In AudioLDM 2 the gain comes from the early steps. On a second set of 96 new prompts, turning guidance off for the first quarter at w = 14 raised PQ by {ci("I1", "win0.25-1_cfg_w14", "cfg_w14", "pq_norm", 3)} over CFG 14 and {ci("I1", "win0.25-1_cfg_w14", "cfg_w7", "pq_norm", 3)} over CFG 7, with no loss in CLAP.
- In ACE-Step 1.5, a flow-matching music model, neither its built-in APG nor the projection alone showed a gain over CFG at the default scale (w = 7). Turning guidance off for the first quarter raised PQ on 96 new prompts, by {ci("L1", W14, "cfg_w14", "pq_norm", 3)} at w = 14 and {ci("L1", W7, "cfg_w7", "pq_norm", 3)} at w = 7, with no evidence of a loss in CLAP. The gain at w = 7 is small and had missed the corrected threshold in the first run.
- The effect depends on the guidance scale. In AudioLDM 2, on the same new prompts, turning guidance off for the first 40% of steps raised CLAP at w = 14 ({ci("I1", "win0.4-1_cfg_w14", "cfg_w14", "clap", 3)}) and lowered it at w = 3.5 ({ci("I1", "win0.4-1_cfg_w3.5", "cfg_w3.5", "clap", 3)}). In Auffusion the effect on CLAP also depended on the scale (difference {ci("H1", "early40_w15_effect", "early40_w5_effect", "clap", 3)}), but the effect on PQ did not.
- The quality metric reacted to saturation, clipping and noise, but not to a 12 dB bass boost. A null result on PQ is therefore not evidence that tonal balance is unchanged.

## 1. Question

CFG computes D(∅) + w (D(y) − D(∅)), where D(y) and D(∅) are the denoised predictions with and without the text. With ΔD = D(y) − D(∅), this equals D(y) + (w − 1) ΔD. APG splits ΔD into a component parallel to D(y) and one orthogonal to it. The parallel component only rescales D(y), by a gain of 1 + (w − 1)c, where c = ⟨ΔD, D(y)⟩ / ‖D(y)‖².

APG is already used in audio systems, including the public ACE-Step code and LongCat-AudioDiT. We did not find a study of what the parallel component does to generated sound, at which steps, or whether the image explanation holds.

## 2. Method

**Models.** Auffusion (100 PNDM steps) and AudioLDM 2 (200 DDIM steps). Both predict noise. ACE-Step 1.5 is described in 3.10. Guidance is computed on the denoised prediction and converted back. With plain CFG our AudioLDM 2 loop matches the original pipeline to within 1.3% relative difference in the final latent.

**Data.** 48 prompts: 24 written for an earlier study and 24 AudioCaps test captions. The tests in 3.5 and 3.6 use 96 other AudioCaps test captions, and the final test in 3.6 uses another 96. Two seeds per prompt. Every condition starts from the same noise for a given prompt and seed.

**Metrics.** Crest factor (peak level minus RMS level), standard deviation of the mel spectrogram, PQ from Audiobox Aesthetics on clips matched to −23 LUFS, and CLAP similarity.

**Statistics.** Seeds are averaged and the prompt is the unit (n = 48, or 96 in 3.5, 3.6 and 3.10). We report paired differences with bootstrap 95% confidence intervals and sign-flip permutation tests, with Holm correction over the primary comparisons of each experiment.

**Decision rule.** Fixed before the main run: we say oversaturation is reduced only if PQ rises (interval above zero) and CLAP does not fall. Settings were chosen only on a separate set of 8 development prompts.

## 3. Results

### 3.1 Removing the parallel component

Auffusion, condition means:

{means(cm, [("No guidance", "nocfg"), ("CFG 5", "cfg_w5"), ("CFG 10", "cfg_w10"), ("CFG 15", "cfg_w15"), ("Orthogonal only, w = 15", "perp_only_w15"), ("Parallel only, w = 15", "par_only_w15")])}

AudioLDM 2, condition means:

{means(c1, [("No guidance", "nocfg"), ("CFG 3.5 (default)", "cfg_w3.5"), ("CFG 7", "cfg_w7"), ("CFG 14", "cfg_w14"), ("Orthogonal only, w = 7", "perp_only_w7"), ("Orthogonal only, w = 14", "perp_only_w14"), ("Parallel only, w = 7", "par_only_w7")])}

Effect of removing the parallel component, relative to CFG at the same w (\\* Holm-adjusted p < 0.05):

{table([("Auffusion, w = 15", "main", P, C), ("AudioLDM 2, w = 7", "C1", "perp_only_w7", "cfg_w7"), ("AudioLDM 2, w = 14", "C1", "perp_only_w14", "cfg_w14")])}

The decision rule is not met in either model. We do not know why crest factor moves in opposite directions. The distance of the average latent from the origin, relative to a single clip, is similar in the two models and does not explain it.

### 3.2 When the parallel component acts

The gain is concentrated in the first quarter of the steps in both models. This suggests that removing the component only there should be enough. In Auffusion it was not. Removing it in the early steps only (calls 0–24) changed mel SD by {ci("A1", "eta3_w15_0-1-1", C, "mel_std_db")} dB, against {ci("main", P, C, "mel_std_db")} dB when it is removed everywhere, and left crest factor unchanged ({ci("A1", "eta3_w15_0-1-1", C, "crest_db")} dB). A large gain does not mark the steps that matter.

### 3.3 The reference point of the projection

"Parallel" is defined relative to the origin of the latent space, which has no clear acoustic meaning. We moved the reference to the latent of silence, the mean latent of 500 ESC-50 clips, and the per-channel mean of the current prediction. The last gave a higher PQ than the origin ({ci("B", "ref_smean_perp_only_w15", P, "pq_norm", 3)}), but not a confirmed gain over plain CFG ({ci("B", "ref_smean_perp_only_w15", C, "pq_norm", 3)}).

### 3.4 Methods that also reduce the orthogonal component

Auffusion, relative to CFG 15 (\\* Holm-adjusted p < 0.05):

{table([("CFG rescale 0.7", "A3", "resc0.7_w15", C), ("Linearly increasing w", "A3", "lin_cfg_w15", C), ("Guidance in the middle half only", "A3", "mid_cfg_w15", C), ("APG with norm limit r = 2.5", "D1", "apg_w15_eta0_r2.5", C)])}

Three of the four change the signal more than removing the parallel component alone. None meets the decision rule. Relative to CFG 5, the best of them on PQ, guidance in the middle half, differs by {ci("A3", "mid_cfg_w15", "cfg_w5", "pq_norm", 3)} in PQ and {ci("A3", "mid_cfg_w15", "cfg_w5", "clap", 3)} in CLAP.
{c2}
### 3.5 Confirming guidance in the middle half

The AudioLDM 2 result above came after several methods had been tried, and its PQ gain did not survive correction. We therefore fixed one test before generating new clips: 96 AudioCaps captions not used before, two seeds, PQ and CLAP as primary metrics, and two primary comparisons. CFG 7 is included because the middle-half schedule averages w = 7.5 over all steps. Differences are middle half at w = 14 minus the condition named (\\* Holm-adjusted p < 0.05; the comparison with CFG 3.5 is for reference and was not tested).

| Compared with | PQ | CLAP |
|---|---|---|
{chr(10).join(f"| {n} | {cell('E1', 'mid_cfg_w14', b, 'pq_norm', 3)} | {cell('E1', 'mid_cfg_w14', b, 'clap', 3)} |" for n, b in [("CFG 14", "cfg_w14"), ("CFG 7", "cfg_w7"), ("CFG 3.5 (default)", "cfg_w3.5")])}

The decision rule is met against both. The gain over CFG 7 means that a lower average scale does not explain it. PQ rose for {int(g("E1", "mid_cfg_w14", "cfg_w7", "pq_norm").n_pos)} of 96 prompts, so the gain is an average, not a guarantee for each clip. 

The same test was then fixed and run in Auffusion with the same prompts and seeds, at w = 15, with CFG 8 as the condition of similar average scale.

| Auffusion, compared with | PQ | CLAP |
|---|---|---|
{chr(10).join(f"| {n} | {cell('F1', 'mid_cfg_w15', b, 'pq_norm', 3)} | {cell('F1', 'mid_cfg_w15', b, 'clap', 3)} |" for n, b in [("CFG 15", "cfg_w15"), ("CFG 8", "cfg_w8"), ("CFG 5 (reference only)", "cfg_w5")])}

The decision rule is not met. The signal still moved toward that of low guidance (crest factor {ci("F1", "mid_cfg_w15", "cfg_w15", "crest_db")} dB against CFG 15), but the scores did not follow. The gain is therefore confirmed in AudioLDM 2 only.

Earlier audio results disagree. ETTA (Appendix F) turned guidance off for the first 40% of steps at w = 3 and most metrics became worse. A 2026 text-to-music system based on ACE-Step 1.5 reported higher CLAP when guidance was limited to t between 0.1 and 0.9 at w = 7. Our test used a high scale and removed guidance at both ends, so the benefit may depend on the scale and on which steps are removed.

### 3.6 Which steps, and at which scale

We tested this in AudioLDM 2 with the same 96 prompts and seeds. The comparisons and their reading were fixed before generation. Differences are relative to CFG at the same w (\\* Holm-adjusted p < 0.05 over eight tests).

| Guidance turned off in | PQ | CLAP |
|---|---|---|
{chr(10).join(f"| {n} | {cell('G1', a, b, 'pq_norm', 3)} | {cell('G1', a, b, 'clap', 3)} |" for n, a, b in [("First 25% of steps, w = 14", "win0.25-1_cfg_w14", "cfg_w14"), ("Last 25% of steps, w = 14", "win0-0.75_cfg_w14", "cfg_w14"), ("First 40% of steps, w = 14", "win0.4-1_cfg_w14", "cfg_w14"), ("First 40% of steps, w = 3.5", "win0.4-1_cfg_w3.5", "cfg_w3.5")])}

The gain comes from the early steps. Turning guidance off at the end is slightly harmful. The same change, no guidance in the first 40% of steps, helps at w = 14 and hurts at w = 3.5. The two effects differ by {ci("G1", "early40_w14_effect", "early40_w3.5_effect", "pq_norm", 3)} in PQ and {ci("G1", "early40_w14_effect", "early40_w3.5_effect", "clap", 3)} in CLAP. The negative result reported by ETTA at w = 3 and our positive result at w = 14 therefore both appear within one model. This is an analysis on prompts we had already used, not a confirmation that dropping the first 25% is the best setting.

The same design in Auffusion, with predictions fixed in advance from the AudioLDM 2 result (ten tests):

| Guidance turned off in | PQ | CLAP |
|---|---|---|
{chr(10).join(f"| {n} | {cell('H1', a, b, 'pq_norm', 3)} | {cell('H1', a, b, 'clap', 3)} |" for n, a, b in [("First 25% of steps, w = 15", "win0.25-1_cfg_w15", "cfg_w15"), ("Last 25% of steps, w = 15", "win0-0.75_cfg_w15", "cfg_w15"), ("First 40% of steps, w = 15", "win0.4-1_cfg_w15", "cfg_w15"), ("First 40% of steps, w = 5", "win0.4-1_cfg_w5", "cfg_w5"), ("Difference of the two 40% effects", "early40_w15_effect", "early40_w5_effect")])}

One prediction held: skipping early guidance is more favourable to CLAP at a high scale than at a low one. The predictions for PQ and for the position of the gain did not hold. In Auffusion it was turning guidance off at the end that raised PQ, the opposite of AudioLDM 2. We found no evidence there that any window beats plain CFG 5 or CFG 8. Which steps to skip therefore cannot be carried over from one model to another.

Because the AudioLDM 2 analysis had reused prompts, we ran a final test there on 96 captions not used in any earlier experiment. Comparisons and decision rules were again fixed before generation (eight tests).

| AudioLDM 2, second set of new prompts | PQ | CLAP |
|---|---|---|
{chr(10).join(f"| {n} | {cell('I1', a, b, 'pq_norm', 3)} | {cell('I1', a, b, 'clap', 3)} |" for n, a, b in [("First 25% off at w = 14, against CFG 14", "win0.25-1_cfg_w14", "cfg_w14"), ("First 25% off at w = 14, against CFG 7", "win0.25-1_cfg_w14", "cfg_w7"), ("First 40% off at w = 14, against CFG 14", "win0.4-1_cfg_w14", "cfg_w14"), ("First 40% off at w = 3.5, against CFG 3.5", "win0.4-1_cfg_w3.5", "cfg_w3.5")])}

The PQ gain from skipping the first quarter is confirmed against both CFG 14 and CFG 7, and CLAP did not fall. The opposite effect on CLAP at high and low scale is confirmed as well. The loss in PQ at w = 3.5 seen earlier was not confirmed.

### 3.7 Diversity between seeds

Work on images reports that strong early guidance reduces diversity (arXiv:2509.22007). We measured the distance (1 − cosine) between the CLAP audio embeddings of the two seeds of each prompt, on clips already generated (four tests, predictions fixed before computing).

| | AudioLDM 2 | Auffusion |
|---|---|---|
| High scale minus low scale (14 vs 3.5; 15 vs 5) | {dv("AudioLDM 2", "cfg_w14", "cfg_w3.5")} | {dv("Auffusion", "cfg_w15", "cfg_w5")} |
| First 25% off minus CFG at the high scale | {dv("AudioLDM 2", "win0.25-1_cfg_w14", "cfg_w14")} | {dv("Auffusion", "win0.25-1_cfg_w15", "cfg_w15")} |

A higher scale made the two clips of a prompt more alike in both models. We could not confirm that skipping the first quarter reverses this, so we have no evidence that diversity explains the PQ gain in AudioLDM 2. Two seeds per prompt give only a rough measure.

### 3.8 What the quality metric can see

We applied known distortions to the CFG 5 clips and measured the change in PQ.

| Distortion | Change in PQ |
|---|---|
{vr("Saturation (tanh), weak, medium, strong", v, ["tanh_2", "tanh_4", "tanh_8"])}
{vr("Clipping at 0.5, 0.25 of the peak", v, ["clip_0.5", "clip_0.25"])}
{vr("White noise, SNR 30, 20, 10 dB", v, ["noise_30", "noise_20", "noise_10"])}
{vr("Bass below 250 Hz, +3, +6, +12 dB", q, ["low_3", "low_6", "low_12"])}
{vr("Treble above 4 kHz, −3, −6 dB", q, ["high_-3", "high_-6"])}

PQ falls steadily with saturation, clipping and noise. No bass boost changed it detectably. Without loudness matching, a 6 dB level increase alone lowers PQ by about 0.10. Since stronger guidance makes clips louder, comparisons across guidance scales should match loudness first.

### 3.9 Tonal balance: a hypothesis that did not transfer

In Auffusion we noticed after the fact that strong CFG raised the share of energy below 250 Hz, and that removing the parallel component raised the share at 4–8 kHz. We wrote both down as hypotheses before generating the AudioLDM 2 clips. Neither was confirmed: {f(bh["mean"][0])} dB [{f(bh.ci_lo[0])}, {f(bh.ci_hi[0])}] and {f(bh["mean"][1])} dB [{f(bh.ci_lo[1])}, {f(bh.ci_hi[1])}]. We treat them as observations about Auffusion only.

### 3.10 A music model with flow matching

The models above predict noise on mel spectrogram latents and were tested on sound effects. We repeated the main comparisons in ACE-Step 1.5 base, a music model that uses flow matching on waveform latents (50 steps, shift 3, 10-second instrumental clips). Its public pipeline already uses APG with w = 7, no parallel component, a norm limit of 2.5 and a momentum of −0.75. We replaced only this guidance call. With the default settings, our version gives the same latent as the original pipeline.

The projection here is applied to the predicted velocity, per channel over time, as in the public code. It is not the same projection as in 3.1, so effect sizes should not be compared directly. Prompts are MusicCaps captions, after removing those that mention vocals or poor recording quality. 96 were used for a first run and another 96 for confirmation, with two seeds each. The six comparisons of the first run were fixed before generation (\\* Holm-adjusted p < 0.05 over twelve tests).

| ACE-Step 1.5, first run | PQ | CLAP |
|---|---|---|
{chr(10).join(f"| {n} | {cell('K1', a, b, 'pq_norm', 3)} | {cell('K1', a, b, 'clap', 3)} |" for n, a, b in [("Built-in APG, w = 7, against CFG 7", "aceapg_w7", "cfg_w7"), ("Projection only, w = 7, against CFG 7", "aceproj_w7", "cfg_w7"), ("First 25% off at w = 14, against CFG 14", W14, "cfg_w14"), ("First 25% off at w = 14, against CFG 7", W14, "cfg_w7"), ("First 25% off at w = 7, against CFG 7", W7, "cfg_w7"), ("First 25% off with built-in APG, w = 7, against built-in APG 7", "win0.25-1_aceapg_w7", "aceapg_w7")])}

At the default scale we found no evidence that APG, or its projection step alone, beats plain CFG. At w = 14 plain CFG broke down (PQ {ka.pq_norm["cfg_w14"]:.2f}, against {ka.pq_norm["cfg_w7"]:.2f} at w = 7). Skipping the first quarter brought PQ back to {ka.pq_norm[W14]:.2f}, and the built-in APG at w = 14 did the same ({ka.pq_norm["aceapg_w14"]:.2f}). Neither gives evidence of a gain over CFG 7, unlike in AudioLDM 2.

Only the comparison at w = 14 met the decision rule. The plan was to confirm that one alone. After seeing the first run we added the comparison at w = 7, which had missed the corrected threshold (p = {g("K1", W7, "cfg_w7", "pq_norm").p_holm:.3f}). Both were fixed before the second run (four tests).

| ACE-Step 1.5, new prompts | PQ | CLAP |
|---|---|---|
| First 25% off at w = 14, against CFG 14 | {cell("L1", W14, "cfg_w14", "pq_norm", 3)} | {cell("L1", W14, "cfg_w14", "clap", 3)} |
| First 25% off at w = 7, against CFG 7 | {cell("L1", W7, "cfg_w7", "pq_norm", 3)} | {cell("L1", W7, "cfg_w7", "clap", 3)} |

Both met the rule on the new prompts. The gain at w = 7 is between 0.1 and 0.2 on a ten-point scale. At w = 14 the window again did not beat CFG 7: PQ {ci("L1", W14, "cfg_w7", "pq_norm", 3)}, CLAP {ci("L1", W14, "cfg_w7", "clap", 3)} (for reference). We did not test whether it also beats the built-in APG, and adding the same window to the built-in APG gave no gain in the first run.

Two checks were made. First, {len(FX)} of the 2,880 clips overflowed in half precision and were regenerated with the diffusion transformer computed in single precision. On 32 prompts generated in both precisions, the gain in PQ at w = 14 was {f(fp["fp16: win0.25-1_cfg_w14 - cfg_w14", "pq_norm"], 3)} in half and {f(fp["fp32: win0.25-1_cfg_w14 - cfg_w14", "pq_norm"], 3)} in single precision. Second, a CLAP model trained on music and speech gave the same reading of the confirmed comparisons: a higher score at w = 14 and no detectable change at w = 7. It replaced the music CLAP model we had planned to use, which could not match captions to clips better than chance in our environment.

## 4. Limitations

- There was no listening test. We make no claim about what listeners would prefer.
- PQ is a learned score and misses bass changes. In Auffusion it is highest without guidance, where the clips follow the text least.
- Only one flow-matching music model was tested, on 10-second instrumental clips. Scores were computed on 16 kHz mono audio, so high frequencies and stereo were not assessed.
- PQ in ACE-Step is already about 7.7 out of 10 at the default setting, which may leave little room for a gain.
- AudioLDM 2 uses CLAP text features as a condition, so CLAP scores may favour it. We compare methods within a model, not models.
- APG's momentum term was tried only on the 8 development prompts.
- Holm correction was applied within each experiment, not across all of them.
- With 48 prompts, small PQ gains cannot be excluded. The upper end of the interval in Auffusion is {f(g("main", P, C, "pq_norm").ci_hi, 3)}.

## 5. References

- S. Sadat, O. Hilliges, R. M. Weber. Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models. ICLR 2025. arXiv:2410.02416
- J. Ho, T. Salimans. Classifier-Free Diffusion Guidance. arXiv:2207.12598
- T. Kynkäänniemi et al. Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models. 2024. arXiv:2404.07724
- X. Wang et al. Analysis of Classifier-Free Guidance Weight Schedulers. TMLR 2024. arXiv:2404.13040
- S. Lin et al. Common Diffusion Noise Schedules and Sample Steps Are Flawed. WACV 2024. arXiv:2305.08891
- J. Xue et al. Auffusion: Leveraging the Power of Diffusion and Large Language Models for Text-to-Audio Generation. arXiv:2401.01044
- H. Liu et al. AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining. arXiv:2308.05734
- A. Tjandra et al. Meta Audiobox Aesthetics. arXiv:2502.05139
- C. Jin, Q. Shi, Y. Gu. Stage-wise Dynamics of Classifier-Free Guidance in Diffusion Models. 2025. arXiv:2509.22007
- S. Lee et al. ETTA: Elucidating the Design Space of Text-to-Audio Models. arXiv:2412.19351
- ACE-Step 1.5. Model and code: https://huggingface.co/ACE-Step/acestep-v15-base
- A. Agostinelli et al. MusicLM: Generating Music From Text (MusicCaps). arXiv:2301.11325
- J. Koh. Instrumental Text-to-Music Generation with Auxiliary Conditioning Branches. 2026. arXiv:2605.21433
- LongCat-AudioDiT. arXiv:2603.29339
"""
(ROOT / "docs" / "REPORT_EN.md").write_text(T, encoding="utf-8", newline="\n"); print(len(T.split()), "words", "C2" in S)
