# Quick run, 2026-12-26 (preliminary)

8 prompts × 2 seeds × 9 guidance conditions = 144 clips. Auffusion, 100 steps, fp16, shared initial latents across conditions.

| File | Content |
|---|---|
| `mel_metrics_10s.csv` | Mel metrics per clip, computed on the first 10.00 s |
| `signal_metrics.csv` | Waveform metrics per clip (LUFS, peak, dynamic range, band energy, ...) |
| `stats_10s.csv` | Paired differences between conditions, with prompt-level bootstrap 95% CIs (10,000 resamples) |
| `meta.json` | Run configuration and environment |
| `recompute_10s.py` | Script that produced the two `_10s` files; it needs the decoded mel arrays, which are not included in the repository |

The decoded mel is 10.24 s long and its last 0.24 s is silent padding. The mel columns in `signal_metrics.csv` (`mel_*`, `clip_*_ratio`, `raw_*`) include that padding, so use `mel_metrics_10s.csv` for mel values.
