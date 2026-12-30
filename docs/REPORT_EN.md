# Does the Parallel Component of Classifier-Free Guidance Cause Oversaturation in Text-to-Audio Diffusion?

Wonseok Kim, Chonnam National University. Technical report, December 2026.

## Summary

Adaptive Projected Guidance (APG) splits the classifier-free guidance (CFG) update into a part parallel to the model's prediction and a part orthogonal to it. In image generation, the parallel part was identified as the main source of oversaturation, and removing it was reported to fix the problem. We tested this in two text-to-audio models, Auffusion and AudioLDM 2, on 48 prompts, and ran confirmation tests on up to 192 further prompts.

- Removing the parallel component gave no evidence of better quality or text alignment in either model. In Auffusion at w = 15 the change in production quality (PQ) was −0.035 [−0.101, +0.037] and in CLAP −0.003 [−0.013, +0.006].
- It did change the signal, but not in the same direction in both models. Crest factor rose in Auffusion (+0.50 [+0.18, +0.82] dB) and fell in AudioLDM 2 (−1.10 [−1.74, −0.45] dB at w = 14).
- Text alignment came almost entirely from the orthogonal component in both models.
- Methods that also shrink the orthogonal component undid more of the signal change in Auffusion, but there we found no evidence that they beat simply using a lower guidance scale.
- In AudioLDM 2, applying guidance only in the middle half of the steps improved both scores. On 96 new prompts, with the test fixed in advance, PQ rose by +0.133 [+0.068, +0.199] and CLAP by +0.019 [+0.004, +0.035] over CFG 7, which has a similar average scale. The same test in Auffusion did not confirm a gain. The method is from earlier work on images.
- In AudioLDM 2 the gain comes from the early steps. On a second set of 96 new prompts, turning guidance off for the first quarter at w = 14 raised PQ by +0.346 [+0.241, +0.455] over CFG 14 and +0.276 [+0.194, +0.361] over CFG 7, with no loss in CLAP.
- The effect depends on the guidance scale. On the same new prompts, turning guidance off for the first 40% of steps raised CLAP at w = 14 (+0.023 [+0.008, +0.039]) and lowered it at w = 3.5 (−0.020 [−0.035, −0.006]). In Auffusion the effect on CLAP also depended on the scale (difference +0.034 [+0.017, +0.052]), but the effect on PQ did not.
- The quality metric reacted to saturation, clipping and noise, but not to a 12 dB bass boost. A null result on PQ is therefore not evidence that tonal balance is unchanged.

## 1. Question

CFG computes D(∅) + w (D(y) − D(∅)), where D(y) and D(∅) are the denoised predictions with and without the text. With ΔD = D(y) − D(∅), this equals D(y) + (w − 1) ΔD. APG splits ΔD into a component parallel to D(y) and one orthogonal to it. The parallel component only rescales D(y), by a gain of 1 + (w − 1)c, where c = ⟨ΔD, D(y)⟩ / ‖D(y)‖².

APG is already used in audio systems, including the public ACE-Step code and LongCat-AudioDiT. We did not find a study of what the parallel component does to generated sound, at which steps, or whether the image explanation holds.

## 2. Method

**Models.** Auffusion (100 PNDM steps) and AudioLDM 2 (200 DDIM steps). Both predict noise. Guidance is computed on the denoised prediction and converted back. With plain CFG our AudioLDM 2 loop matches the original pipeline to within 1.3% relative difference in the final latent.

**Data.** 48 prompts: 24 written for an earlier study and 24 AudioCaps test captions. The tests in 3.5 and 3.6 use 96 other AudioCaps test captions, and the final test in 3.6 uses another 96. Two seeds per prompt. Every condition starts from the same noise for a given prompt and seed.

**Metrics.** Crest factor (peak level minus RMS level), standard deviation of the mel spectrogram, PQ from Audiobox Aesthetics on clips matched to −23 LUFS, and CLAP similarity.

**Statistics.** Seeds are averaged and the prompt is the unit (n = 48, or 96 in 3.5 and 3.6). We report paired differences with bootstrap 95% confidence intervals and sign-flip permutation tests, with Holm correction over the primary comparisons of each experiment.

**Decision rule.** Fixed before the main run: we say oversaturation is reduced only if PQ rises (interval above zero) and CLAP does not fall. Settings were chosen only on a separate set of 8 development prompts.

## 3. Results

### 3.1 Removing the parallel component

Auffusion, condition means:

| Condition | Crest factor (dB) | Mel SD (dB) | PQ | CLAP | LUFS |
|---|---|---|---|---|---|
| No guidance | 23.6 | 14.3 | 6.09 | 0.423 | −23.7 |
| CFG 5 | 20.1 | 16.5 | 5.76 | 0.595 | −20.1 |
| CFG 10 | 18.7 | 18.8 | 5.72 | 0.592 | −18.0 |
| CFG 15 | 17.9 | 20.4 | 5.64 | 0.578 | −17.0 |
| Orthogonal only, w = 15 | 18.4 | 19.2 | 5.60 | 0.576 | −17.6 |
| Parallel only, w = 15 | 21.9 | 17.2 | 6.10 | 0.447 | −21.3 |

AudioLDM 2, condition means:

| Condition | Crest factor (dB) | Mel SD (dB) | PQ | CLAP | LUFS |
|---|---|---|---|---|---|
| No guidance | 24.5 | 13.7 | 6.15 | 0.276 | −27.8 |
| CFG 3.5 (default) | 20.9 | 16.1 | 6.36 | 0.537 | −21.7 |
| CFG 7 | 19.2 | 18.1 | 6.45 | 0.566 | −19.0 |
| CFG 14 | 18.3 | 19.6 | 6.40 | 0.555 | −17.5 |
| Orthogonal only, w = 7 | 18.3 | 17.2 | 6.45 | 0.573 | −18.0 |
| Orthogonal only, w = 14 | 17.2 | 18.6 | 6.36 | 0.579 | −16.4 |
| Parallel only, w = 7 | 26.0 | 15.0 | 6.12 | 0.307 | −28.9 |

Effect of removing the parallel component, relative to CFG at the same w (\* Holm-adjusted p < 0.05):

| | Crest factor (dB) | Mel SD (dB) | PQ | CLAP |
|---|---|---|---|---|
| Auffusion, w = 15 | +0.50 [+0.18, +0.82]\* | −1.25 [−1.64, −0.89]\* | −0.035 [−0.101, +0.037] | −0.003 [−0.013, +0.006] |
| AudioLDM 2, w = 7 | −0.92 [−1.43, −0.43]\* | −0.91 [−1.69, −0.25] | +0.007 [−0.072, +0.087] | +0.007 [−0.007, +0.025] |
| AudioLDM 2, w = 14 | −1.10 [−1.74, −0.45]\* | −0.94 [−2.06, −0.06] | −0.040 [−0.123, +0.040] | +0.024 [+0.003, +0.047] |

The decision rule is not met in either model. We do not know why crest factor moves in opposite directions. The distance of the average latent from the origin, relative to a single clip, is similar in the two models and does not explain it.

### 3.2 When the parallel component acts

The gain is concentrated in the first quarter of the steps in both models. This suggests that removing the component only there should be enough. In Auffusion it was not. Removing it in the early steps only (calls 0–24) changed mel SD by −0.57 [−0.89, −0.28] dB, against −1.25 [−1.64, −0.89] dB when it is removed everywhere, and left crest factor unchanged (+0.01 [−0.24, +0.25] dB). A large gain does not mark the steps that matter.

### 3.3 The reference point of the projection

"Parallel" is defined relative to the origin of the latent space, which has no clear acoustic meaning. We moved the reference to the latent of silence, the mean latent of 500 ESC-50 clips, and the per-channel mean of the current prediction. The last gave a higher PQ than the origin (+0.076 [+0.030, +0.126]), but not a confirmed gain over plain CFG (+0.041 [−0.024, +0.112]).

### 3.4 Methods that also reduce the orthogonal component

Auffusion, relative to CFG 15 (\* Holm-adjusted p < 0.05):

| | Crest factor (dB) | Mel SD (dB) | PQ | CLAP |
|---|---|---|---|---|
| CFG rescale 0.7 | +1.64 [+1.13, +2.17]\* | −2.78 [−3.38, −2.23]\* | −0.032 [−0.109, +0.044] | +0.012 [−0.001, +0.025] |
| Linearly increasing w | +0.99 [+0.26, +1.76] | −1.37 [−2.05, −0.75]\* | −0.029 [−0.145, +0.086] | −0.019 [−0.033, −0.004] |
| Guidance in the middle half only | +2.38 [+1.21, +3.63]\* | −2.84 [−3.79, −1.94]\* | +0.068 [−0.063, +0.201] | +0.009 [−0.007, +0.025] |
| APG with norm limit r = 2.5 | +1.85 [+1.20, +2.54]\* | −3.04 [−3.80, −2.34]\* | −0.050 [−0.151, +0.049] | +0.012 [−0.001, +0.026] |

Three of the four change the signal more than removing the parallel component alone. None meets the decision rule. Relative to CFG 5, the best of them on PQ, guidance in the middle half, differs by −0.055 [−0.186, +0.073] in PQ and −0.008 [−0.027, +0.010] in CLAP.

The two strongest repairs were then tried on AudioLDM 2 at w = 14, compared with CFG 14 (\* Holm-adjusted p < 0.05):

| | Crest factor (dB) | Mel SD (dB) | PQ | CLAP |
|---|---|---|---|---|
| CFG rescale 0.7 | +0.08 [−0.43, +0.60] | −1.55 [−2.49, −0.80]\* | +0.060 [−0.004, +0.128] | +0.030 [+0.012, +0.050]\* |
| Guidance in the middle half only | +0.15 [−1.18, +1.48] | −2.02 [−3.92, −0.36] | +0.147 [+0.024, +0.269] | +0.041 [+0.016, +0.069]\* |

### 3.5 Confirming guidance in the middle half

The AudioLDM 2 result above came after several methods had been tried, and its PQ gain did not survive correction. We therefore fixed one test before generating new clips: 96 AudioCaps captions not used before, two seeds, PQ and CLAP as primary metrics, and two primary comparisons. CFG 7 is included because the middle-half schedule averages w = 7.5 over all steps. Differences are middle half at w = 14 minus the condition named (\* Holm-adjusted p < 0.05; the comparison with CFG 3.5 is for reference and was not tested).

| Compared with | PQ | CLAP |
|---|---|---|
| CFG 14 | +0.169 [+0.089, +0.251]\* | +0.017 [+0.002, +0.031]\* |
| CFG 7 | +0.133 [+0.068, +0.199]\* | +0.019 [+0.004, +0.035]\* |
| CFG 3.5 (default) | +0.191 [+0.114, +0.270] | +0.044 [+0.027, +0.062] |

The decision rule is met against both. The gain over CFG 7 means that a lower average scale does not explain it. PQ rose for 66 of 96 prompts, so the gain is an average, not a guarantee for each clip. 

The same test was then fixed and run in Auffusion with the same prompts and seeds, at w = 15, with CFG 8 as the condition of similar average scale.

| Auffusion, compared with | PQ | CLAP |
|---|---|---|
| CFG 15 | +0.022 [−0.077, +0.125] | +0.016 [−0.001, +0.031] |
| CFG 8 | −0.093 [−0.180, −0.005] | −0.011 [−0.021, +0.000] |
| CFG 5 (reference only) | −0.113 [−0.201, −0.026] | −0.020 [−0.030, −0.010] |

The decision rule is not met. The signal still moved toward that of low guidance (crest factor +3.05 [+2.40, +3.75] dB against CFG 15), but the scores did not follow. The gain is therefore confirmed in AudioLDM 2 only.

Earlier audio results disagree. ETTA (Appendix F) turned guidance off for the first 40% of steps at w = 3 and most metrics became worse. A 2026 text-to-music system based on ACE-Step 1.5 reported higher CLAP when guidance was limited to t between 0.1 and 0.9 at w = 7. Our test used a high scale and removed guidance at both ends, so the benefit may depend on the scale and on which steps are removed.

### 3.6 Which steps, and at which scale

We tested this in AudioLDM 2 with the same 96 prompts and seeds. The comparisons and their reading were fixed before generation. Differences are relative to CFG at the same w (\* Holm-adjusted p < 0.05 over eight tests).

| Guidance turned off in | PQ | CLAP |
|---|---|---|
| First 25% of steps, w = 14 | +0.215 [+0.142, +0.294]\* | +0.025 [+0.010, +0.039]\* |
| Last 25% of steps, w = 14 | −0.034 [−0.061, −0.006]\* | −0.018 [−0.025, −0.011]\* |
| First 40% of steps, w = 14 | +0.121 [+0.037, +0.209]\* | +0.029 [+0.015, +0.044]\* |
| First 40% of steps, w = 3.5 | −0.086 [−0.141, −0.032]\* | −0.031 [−0.047, −0.015]\* |

The gain comes from the early steps. Turning guidance off at the end is slightly harmful. The same change, no guidance in the first 40% of steps, helps at w = 14 and hurts at w = 3.5. The two effects differ by +0.207 [+0.133, +0.281] in PQ and +0.060 [+0.042, +0.078] in CLAP. The negative result reported by ETTA at w = 3 and our positive result at w = 14 therefore both appear within one model. This is an analysis on prompts we had already used, not a confirmation that dropping the first 25% is the best setting.

The same design in Auffusion, with predictions fixed in advance from the AudioLDM 2 result (ten tests):

| Guidance turned off in | PQ | CLAP |
|---|---|---|
| First 25% of steps, w = 15 | −0.033 [−0.132, +0.071] | +0.007 [−0.008, +0.021] |
| Last 25% of steps, w = 15 | +0.063 [+0.024, +0.103]\* | +0.003 [−0.002, +0.009] |
| First 40% of steps, w = 15 | +0.053 [−0.044, +0.152] | +0.021 [+0.005, +0.037] |
| First 40% of steps, w = 5 | +0.075 [−0.011, +0.159] | −0.013 [−0.027, +0.000] |
| Difference of the two 40% effects | −0.022 [−0.120, +0.075] | +0.034 [+0.017, +0.052]\* |

One prediction held: skipping early guidance is more favourable to CLAP at a high scale than at a low one. The predictions for PQ and for the position of the gain did not hold. In Auffusion it was turning guidance off at the end that raised PQ, the opposite of AudioLDM 2. We found no evidence there that any window beats plain CFG 5 or CFG 8. Which steps to skip therefore cannot be carried over from one model to another.

Because the AudioLDM 2 analysis had reused prompts, we ran a final test there on 96 captions not used in any earlier experiment. Comparisons and decision rules were again fixed before generation (eight tests).

| AudioLDM 2, second set of new prompts | PQ | CLAP |
|---|---|---|
| First 25% off at w = 14, against CFG 14 | +0.346 [+0.241, +0.455]\* | +0.017 [+0.002, +0.031] |
| First 25% off at w = 14, against CFG 7 | +0.276 [+0.194, +0.361]\* | +0.021 [+0.004, +0.038] |
| First 40% off at w = 14, against CFG 14 | +0.277 [+0.165, +0.390]\* | +0.023 [+0.008, +0.039]\* |
| First 40% off at w = 3.5, against CFG 3.5 | −0.032 [−0.094, +0.028] | −0.020 [−0.035, −0.006]\* |

The PQ gain from skipping the first quarter is confirmed against both CFG 14 and CFG 7, and CLAP did not fall. The opposite effect on CLAP at high and low scale is confirmed as well. The loss in PQ at w = 3.5 seen earlier was not confirmed.

### 3.7 Diversity between seeds

Work on images reports that strong early guidance reduces diversity (arXiv:2509.22007). We measured the distance (1 − cosine) between the CLAP audio embeddings of the two seeds of each prompt, on clips already generated (four tests, predictions fixed before computing).

| | AudioLDM 2 | Auffusion |
|---|---|---|
| High scale minus low scale (14 vs 3.5; 15 vs 5) | −0.082 [−0.111, −0.055]\* | −0.030 [−0.047, −0.013]\* |
| First 25% off minus CFG at the high scale | +0.006 [−0.017, +0.028] | +0.019 [+0.002, +0.036] |

A higher scale made the two clips of a prompt more alike in both models. We could not confirm that skipping the first quarter reverses this, so we have no evidence that diversity explains the PQ gain in AudioLDM 2. Two seeds per prompt give only a rough measure.

### 3.8 What the quality metric can see

We applied known distortions to the CFG 5 clips and measured the change in PQ.

| Distortion | Change in PQ |
|---|---|
| Saturation (tanh), weak, medium, strong | −0.062, −0.218, −0.460 |
| Clipping at 0.5, 0.25 of the peak | −0.057, −0.220 |
| White noise, SNR 30, 20, 10 dB | −0.234, −0.503, −0.937 |
| Bass below 250 Hz, +3, +6, +12 dB | +0.005, +0.005, −0.006 |
| Treble above 4 kHz, −3, −6 dB | −0.017, −0.038 |

PQ falls steadily with saturation, clipping and noise. No bass boost changed it detectably. Without loudness matching, a 6 dB level increase alone lowers PQ by about 0.10. Since stronger guidance makes clips louder, comparisons across guidance scales should match loudness first.

### 3.9 Tonal balance: a hypothesis that did not transfer

In Auffusion we noticed after the fact that strong CFG raised the share of energy below 250 Hz, and that removing the parallel component raised the share at 4–8 kHz. We wrote both down as hypotheses before generating the AudioLDM 2 clips. Neither was confirmed: +0.72 dB [−1.20, +2.70] and +0.55 dB [−0.22, +1.40]. We treat them as observations about Auffusion only.

## 4. Limitations

- There was no listening test. We make no claim about what listeners would prefer.
- PQ is a learned score and misses bass changes. In Auffusion it is highest without guidance, where the clips follow the text least.
- Both models generate mel spectrograms and predict noise. Waveform-latent and flow-matching models were not tested.
- The prompts are sound effects and scenes, not music.
- AudioLDM 2 uses CLAP text features as a condition, so CLAP scores may favour it. We compare methods within a model, not models.
- APG's momentum term was tried only on the 8 development prompts.
- With 48 prompts, small PQ gains cannot be excluded. The upper end of the interval in Auffusion is +0.037.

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
- J. Koh. Instrumental Text-to-Music Generation with Auxiliary Conditioning Branches. 2026. arXiv:2605.21433
- LongCat-AudioDiT. arXiv:2603.29339
