# When Should Guidance Act in Text-to-Audio Diffusion?

Strong classifier-free guidance (CFG) makes text-to-audio models follow the prompt, but it can push the sound away from real audio. This repository tests two training-free changes to CFG in [Auffusion](https://github.com/happylittlecat2333/Auffusion), [AudioLDM 2](https://huggingface.co/cvssp/audioldm2) and the music model [ACE-Step 1.5](https://huggingface.co/ACE-Step/acestep-v15-base):

1. removing the CFG component parallel to the prediction, the projection step of Adaptive Projected Guidance (APG) [1], which is reported to reduce oversaturation in images;
2. turning CFG off in part of the sampling steps, as proposed for images [2].

**Report:** [`docs/REPORT_EN.md`](docs/REPORT_EN.md) · **Audio examples:** download the repository and open [`demo/index.html`](demo/index.html)

## Findings

| Change | AudioLDM 2 | ACE-Step 1.5 (music) | Auffusion |
|---|---|---|---|
| Remove the parallel component | No evidence of a gain | No evidence of a gain (w = 7) | No evidence of a gain |
| CFG off in the first quarter of the steps | **PQ rose, confirmed on 96 new prompts** | **PQ rose on 96 new prompts** | Not confirmed |

- **Removing the parallel component changes the signal, but in opposite directions.** Crest factor rose in Auffusion (+0.50 dB at w = 15) and fell in AudioLDM 2 (−1.10 dB at w = 14).
- **In AudioLDM 2, early guidance is what hurts at a high scale.** With CFG off in the first quarter at w = 14, PQ rose by +0.346 [+0.241, +0.455] over CFG 14 and by +0.276 [+0.194, +0.361] over CFG 7. CLAP did not fall.
- **In ACE-Step 1.5 the same change raised PQ** by +0.584 [+0.424, +0.750] at w = 14 and by +0.182 [+0.104, +0.268] at the default w = 7, each against CFG at the same scale. At w = 14 this repairs a setting that has broken down and is not better than CFG 7. The gain at w = 7 is small and had missed the corrected threshold in the first run.
- **The model's built-in APG was not better than plain CFG at w = 7** (PQ +0.033 [−0.019, +0.087]).
- **The effect depends on the scale.** In AudioLDM 2, with CFG off in the first 40% of steps, CLAP rose at w = 14 (+0.023) and fell at w = 3.5 (−0.020).
- **The setting does not transfer between models.** None of the tested windows was confirmed to beat a lower CFG scale in Auffusion.
- **PQ misses bass changes.** It fell with added saturation, clipping and noise, but not with a 12 dB bass boost.

PQ is the production quality score of Audiobox Aesthetics, measured after matching loudness to −23 LUFS. CLAP measures agreement with the prompt. Brackets are 95% confidence intervals.

## Evaluation

- 48 prompts for the main analysis and 96 other AudioCaps captions for confirmation in both models. A further 96 were used for the final test in AudioLDM 2.
- ACE-Step 1.5: 96 MusicCaps captions for a first run and 96 others for confirmation.
- Two seeds per prompt. All conditions of a prompt start from the same noise.
- The prompt is the statistical unit. Paired differences with bootstrap 95% confidence intervals, sign-flip permutation tests, and Holm correction.
- Decision rule: a change counts as an improvement only if PQ rises and CLAP does not fall.

**Limitations.** All scores are automatic and there was no listening test. Only one music model was tested, on 10-second instrumental clips scored as 16 kHz mono. Guidance in a limited interval is an existing method; this work tests when it helps in three audio models.

## Repository

| Path | Content |
|---|---|
| [`src/guidance.py`](src/guidance.py) | CFG, APG, parallel-only and orthogonal-only guidance, computed on the denoised prediction |
| [`src/pipeline_apg.py`](src/pipeline_apg.py), [`src/pipeline_aldm2.py`](src/pipeline_aldm2.py) | Sampling loops for Auffusion and AudioLDM 2 with guidance schedules and per-step logs |
| [`src/pipeline_ace.py`](src/pipeline_ace.py) | Replaceable guidance for the ACE-Step 1.5 pipeline in diffusers |
| [`src/signal_metrics.py`](src/signal_metrics.py) | Crest factor, loudness, dynamic range, noise floor, band energy, mel statistics |
| [`scripts/`](scripts) | Generation, scoring, statistics, report and demo |
| [`results/`](results) | Per-clip scores and statistics. `*_compare/stats.csv` holds the tests in the report |
| [`prompts/`](prompts) | Prompt sets. The `music*.json` files are captions from [MusicCaps](https://huggingface.co/datasets/google/MusicCaps) (Google, CC BY-SA 4.0), filtered and sampled |
| [`tests/`](tests) | Unit tests for the guidance math and schedules |

The report tables are produced from the CSV files by `scripts/make_report.py`. Generated audio is not included, except for the demo clips.

## Setup

```bash
git clone https://github.com/freeycfreeyc/auffusion-apg.git
cd auffusion-apg

git clone https://github.com/happylittlecat2333/Auffusion third_party/Auffusion
git -C third_party/Auffusion checkout f44233d1d0f6444653606b6189e090e999d79656

conda create -n apg python=3.10 -y && conda activate apg
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r environment/requirements.txt

python -m pytest -q                         # unit tests
python scripts/smoke_test.py --dtype fp32   # one sample (CUDA GPU)
```

AudioLDM 2 was run in a separate environment with diffusers 0.32.2, and ACE-Step 1.5 with a development version of diffusers (0.44.0.dev0).

## References

1. S. Sadat, O. Hilliges, R. M. Weber. *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models.* ICLR 2025. [arXiv:2410.02416](https://arxiv.org/abs/2410.02416)
2. T. Kynkäänniemi et al. *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models.* 2024. [arXiv:2404.07724](https://arxiv.org/abs/2404.07724)
3. K.J. Park, W.S. Kim, H.R. Lim, J.S. Han, H.H. Kim. *Analysis of Text-to-Audio Generation Performance of Sparse Cross-Attention by Guidance Strength.* Proc. KDCS Fall Conference, 2026 (poster, in Korean). This earlier study motivated the present one.

## Author

[Wonseok Kim](https://github.com/freeycfreeyc), Chonnam National University. The project began in the GDG on Campus CNU AI team "Adaptive Diffusion".
