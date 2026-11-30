"""Signal statistics (CLAUDE.md 8.1) + mel clipping statistics specific to Auffusion.

Auffusion mel normalisation (FINDINGS F7): log-magnitude mel is clamped to
[log 1e-5, log 200] and min-max scaled to [0, 1]; after VAE decoding the image is
clamped to [0, 1] again. `clip_low_ratio` / `clip_high_ratio` measure how much of
the decoded mel falls outside that range before the clamp (the audio analogue of
pixel saturation).
"""
from __future__ import annotations

import numpy as np
import pyloudnorm
from scipy.signal import stft

SR = 16000
N_FFT, WIN, HOP = 2048, 1024, 160
BANDS = [(0, 250), (250, 1000), (1000, 2000), (2000, 4000), (4000, 8001)]
LOG_MIN, LOG_MAX = np.log(1e-5), np.log(200.0)
NEPER_TO_DB = 20.0 / np.log(10.0)  # natural-log magnitude -> dB


def _db(x, eps=1e-10):
    return 20.0 * np.log10(np.maximum(x, eps))


def frame_rms_db(x: np.ndarray) -> np.ndarray:
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx]
    return 20.0 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-10)


def wav_metrics(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    peak = np.abs(x).max()
    rms = np.sqrt((x ** 2).mean())
    fdb = frame_rms_db(x)
    try:
        lufs = pyloudnorm.Meter(SR).integrated_loudness(x)
    except Exception:  # too short / silent
        lufs = float("nan")

    f, _, Z = stft(x, fs=SR, window="hann", nperseg=WIN, noverlap=WIN - HOP, nfft=N_FFT)
    mag = np.abs(Z)                      # [freq, frames]
    power = mag ** 2
    ltas = power.mean(axis=1)
    total = ltas.sum() + 1e-20
    out = {
        "peak_dbfs": float(_db(peak)),
        "clip_ratio": float((np.abs(x) >= 0.999).mean()),
        "rms_dbfs": float(_db(rms)),
        "crest_db": float(_db(peak) - _db(rms)),
        "lufs": float(lufs),
        "dyn_range_db": float(np.percentile(fdb, 95) - np.percentile(fdb, 5)),
        "noise_floor_db": float(np.percentile(fdb, 10)),
    }
    for lo, hi in BANDS:
        sel = (f >= lo) & (f < hi)
        out[f"band_db_{lo}_{min(hi, 8000)}"] = float(10.0 * np.log10(ltas[sel].sum() / total + 1e-20))
    frame_mag_sum = mag.sum(axis=0) + 1e-12
    out["centroid_hz"] = float(((f[:, None] * mag).sum(axis=0) / frame_mag_sum).mean())
    p = np.maximum(power, 1e-10)
    out["flatness"] = float((np.exp(np.log(p).mean(axis=0)) / p.mean(axis=0)).mean())
    return out


def mel_metrics(norm_raw: np.ndarray) -> dict:
    """norm_raw: decoded mel image in [0,1] scale before clamp (see pipeline_apg.decode)."""
    clamped = np.clip(norm_raw, 0.0, 1.0)
    logmel = clamped * (LOG_MAX - LOG_MIN) + LOG_MIN
    return {
        "mel_mean": float(clamped.mean()),
        "mel_std": float(clamped.std()),
        "mel_std_db": float(logmel.std() * NEPER_TO_DB),
        "clip_low_ratio": float((norm_raw < 0.0).mean()),
        "clip_high_ratio": float((norm_raw > 1.0).mean()),
        "raw_p1": float(np.percentile(norm_raw, 1)),
        "raw_p99": float(np.percentile(norm_raw, 99)),
        "raw_min": float(norm_raw.min()),
        "raw_max": float(norm_raw.max()),
    }
