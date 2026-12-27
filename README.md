# Auffusion × APG: Oversaturation in Text-to-Audio Diffusion

Why do text-to-audio outputs degrade when classifier-free guidance (CFG) is turned up, and can a training-free fix from image diffusion help?
This repository studies **audio oversaturation** in [Auffusion](https://github.com/happylittlecat2333/Auffusion) and tests **Adaptive Projected Guidance** (APG; Sadat, Hilliges, and Weber, ICLR 2025) as a replacement for CFG.

> **Status (Dec 2026):** guidance implementation and unit tests are complete. A small preliminary run (8 prompts × 2 seeds) is reported below; audio quality, text alignment and listening tests have not been evaluated yet.

| | |
|---|---|
| **Question** | Does high CFG oversaturate audio the way it oversaturates images, and does APG fix it? |
| **Hypothesis** | From audio engineering: the CFG component parallel to the prediction is a pure gain that acts like an *expander*, pushing mel values past the fixed range into clipping |
| **Team** | GDG on Campus Chonnam National University, AI team "Adaptive Diffusion" |
| **Role** | Wonseok Kim: research lead (study design, implementation, evaluation design); first-author paper in preparation |

## Motivation

Our earlier study applied sparse cross-attention (PLADIS) to Auffusion [1]. Its gap to dense attention shrank consistently as the CFG scale was lowered: with CFG off, only 10–24% of the gap at CFG 7.5 remained across CLAP, AQAScore and Audiobox PQ. This pointed to guidance strength as the key variable. In image diffusion, high CFG scales are known to cause oversaturation, and APG reduces it by removing the guidance component that only rescales the image.

## Idea

Write CFG in the denoised ($\hat{x}_0$) space, with $D(y)$ the text-conditioned estimate and $D(\varnothing)$ the unconditional one:

$$
\hat{D} = D(y) + (w-1)\,\Delta D, \qquad \Delta D = D(y) - D(\varnothing).
$$

Split the update into a part parallel to $D(y)$ and a part orthogonal to it:

$$
\Delta D^{\parallel} = c\,D(y), \quad c = \frac{\langle \Delta D, D(y)\rangle}{\langle D(y), D(y)\rangle}, \qquad \Delta D^{\perp} = \Delta D - \Delta D^{\parallel}.
$$

The parallel part only rescales the estimate, $D(y) + (w-1)\Delta D^{\parallel} = [\,1 + (w-1)c\,]\,D(y)$, which acts as a gain. APG keeps the orthogonal part and down-weights the parallel part ($\eta = 0$), optionally with norm rescaling and reverse momentum.

**Audio hypothesis.** Auffusion normalizes log-mel spectrograms to a fixed range and clamps decoded values to $[0, 1]$ (see [`docs/FINDINGS.md`](docs/FINDINGS.md), F7). A gain above 1 should therefore act like an *expander*: it widens the dynamic range around a fixed mid-level and pushes values into clipping, the audio analogue of pixel saturation.

## What is implemented

```mermaid
flowchart LR
    P["Text prompt"] --> U["U-Net<br/>ε(z_t, y), ε(z_t, ∅)"]
    U --> X["ε → x̂₀<br/>D(y), D(∅)  (float64)"]
    X --> G["Guidance step<br/>cfg · apg · par_only · perp_only"]
    G --> S["x̂₀ → ε<br/>scheduler step"]
    S -->|next step| U
    S --> V["VAE decoder<br/>latent → mel"]
    V --> H["HiFi-GAN vocoder<br/>mel → waveform"]
```

The guidance step is the only part that changes between conditions. Everything else is the upstream Auffusion pipeline, wrapped rather than modified.

| Component | Description |
|---|---|
| [`src/guidance.py`](src/guidance.py) | `guide_x0(mode=...)` with four modes: `cfg`, `apg`, `par_only`, `perp_only`. Projection in float64 per sample over (C, H, W); ε ↔ $\hat{x}_0$ conversion; momentum buffer and norm threshold as in the APG reference code |
| [`src/pipeline_apg.py`](src/pipeline_apg.py) | Wrapper around the upstream Auffusion pipeline (upstream code is not modified): swaps the guidance step, reuses fixed initial latents, logs per-step guidance statistics, and saves the mel-spectrogram before clamping |
| [`src/signal_metrics.py`](src/signal_metrics.py) | Signal-level metrics: peak and RMS level, crest factor, LUFS, dynamic range, noise floor, band energy, spectral centroid and flatness, and mel clip ratios (`clip_low_ratio`, `clip_high_ratio`) |
| [`tests/`](tests/test_guidance.py) | Unit tests: APG with η = 1 equals CFG, orthogonality of the perpendicular update, parallel + perpendicular = CFG, ε ↔ $\hat{x}_0$ round-trip on the real noise schedule, norm threshold, momentum, batch independence |

Per-step logs record $\lVert D(y)\rVert$, $\lVert \Delta D\rVert$, the cosine between them, the parallel ratio, and the effective gain $1 + (w-1)\,\eta\,c$, so the gain hypothesis can be checked directly during sampling.

## Preliminary results

8 prompts × 2 seeds per condition, the same initial latents across conditions, 100 steps, fp16. Mel standard deviation is measured on the first 10 s of the decoded mel, clamped to $[0, 1]$ and converted to dB.

| Condition | Mel std (dB) | LUFS |
|---|---:|---:|
| No CFG ($w$ = 1) | 14.2 | −23.9 |
| CFG 3 | 15.5 | −21.5 |
| CFG 5 | 16.3 | −19.4 |
| CFG 7.5 | 17.8 | −17.6 |
| CFG 10 | 18.4 | −16.4 |
| CFG 15 | 19.9 | −15.0 |
| Orthogonal part only, $w$ = 10 | 16.8 | −17.7 |
| Orthogonal part only, $w$ = 15 | 17.0 | −15.3 |
| Parallel part only, $w$ = 10 | 16.2 | −22.7 |

- **Mel standard deviation grows with the CFG scale:** +3.6 dB from CFG 5 to CFG 15 (95% CI [2.4, 4.8]).
- **Removing the parallel part reduces the growth:** −2.8 dB relative to CFG at $w$ = 15 (95% CI [−5.8, −0.5]). Loudness still rises, so the parallel part does not explain every change.
- **Almost no clipping at the upper limit:** across all 144 clips, only one decoded mel value exceeded 1 in the first 10 s. That part of the hypothesis is not supported by this run.

"Orthogonal part only" is APG with $\eta = 0$, without norm rescaling or momentum. CIs are prompt-level bootstrap intervals over 8 prompts. A wider or narrower mel distribution is not by itself a measure of audio quality.

Per-clip values: [`results/quick_20261226_fp16/`](results/quick_20261226_fp16/)

## Planned experiments

1. **CFG sweep** ($w$ = 1, 3, 5, 7.5, 10, 15) on a larger prompt set: does oversaturation appear, and what does it look like in audio (dynamic range, noise floor, clipping, band balance)?
2. **CFG vs. APG** at matched $w$, plus `par_only` / `perp_only` ablations to separate the effect of each component.
3. **Evaluation:** text–audio alignment (CLAP, AQAScore), Audiobox Aesthetics, and signal statistics measured against vocoder-resynthesized reference audio. Statistics use prompt-level bootstrap 95% CIs.

## Quick start

```bash
git clone https://github.com/freeycfreeyc/auffusion-apg.git
cd auffusion-apg

# upstream Auffusion (read-only, pinned commit)
git clone https://github.com/happylittlecat2333/Auffusion third_party/Auffusion
git -C third_party/Auffusion checkout f44233d1d0f6444653606b6189e090e999d79656

conda create -n apg python=3.10 -y && conda activate apg
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r environment/requirements.txt

python -m pytest -q                         # unit tests
python scripts/smoke_test.py --dtype fp32   # one sample + timing (CUDA GPU)
python scripts/sanity_t7.py                 # end-to-end check: APG(η=1) == CFG
```

The full run procedure is in [`docs/DESKTOP_RUN.md`](docs/DESKTOP_RUN.md).

Proposal slides (Korean, Dec 2026): [`docs/proposal_slides.pdf`](docs/proposal_slides.pdf)

## Repository layout

```
src/            guidance, pipeline wrapper, signal metrics
scripts/        smoke test, end-to-end sanity check, quick run, analysis
tests/          unit tests for the guidance math
prompts/        prompt sets (quick run: 8 prompts, 2 per type)
results/        preliminary run: per-clip metrics and statistics
docs/           findings from reading the upstream code, run guide, pilot plan, proposal slides (Korean)
CLAUDE.md       full experiment protocol (Korean)
```

## References

1. K.J. Park, W.S. Kim, H.R. Lim, J.S. Han, H.H. Kim. *Analysis of Text-to-Audio Generation Performance of Sparse Cross-Attention by Guidance Strength.* Proc. KDCS Fall Conference, 2026 (poster, in Korean).

2. S. Sadat, O. Hilliges, R. M. Weber. *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models.* ICLR 2025. [arXiv:2410.02416](https://arxiv.org/abs/2410.02416)
3. J. Xue et al. *Auffusion: Leveraging the Power of Diffusion and Large Language Models for Text-to-Audio Generation.* 2024. [arXiv:2401.01044](https://arxiv.org/abs/2401.01044)

## Author

[Wonseok Kim](https://github.com/freeycfreeyc) (research lead), GDG on Campus Chonnam National University, AI team "Adaptive Diffusion"
