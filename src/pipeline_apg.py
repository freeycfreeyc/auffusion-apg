"""Auffusion wrapper with replaceable guidance (no upstream modification).

The denoising loop mirrors third_party/Auffusion/auffusion_pipeline.py
(AuffusionPipeline.__call__, lines 907-1035 at commit f44233d) with one change:
the CFG line (line 984) is replaced by
    eps -> D (float64) -> guide_x0 -> D -> eps.
For mode="cfg" this is mathematically identical to the upstream CFG
(checked end-to-end by scripts/sanity_t7.py).
"""
from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "Auffusion"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from src.guidance import MomentumBuffer, eps_to_x0, guide_x0, x0_to_eps  # noqa: E402

SR = 16000
AUDIO_LEN = 10 * SR
LATENT_SHAPE = (1, 4, 32, 128)  # 256x1024 mel image / VAE factor 8


# ---------------------------------------------------------------------------
# condition ids
# ---------------------------------------------------------------------------

@dataclass
class Cond:
    cond_id: str
    mode: str
    w: float
    eta: float = 0.0
    r: Optional[float] = None
    beta: Optional[float] = None
    eta_seg: Optional[tuple] = None  # eta for calls 0-24, 25-74, 75-end
    ref: Optional[str] = None        # silence | mean | smean (None = latent origin)
    wsched: Optional[str] = None     # lin | mid | win
    win: Optional[tuple] = None      # (a, b): guidance only for calls in [a*n, b*n), 1 outside


SEG = (25, 75)  # first call of the middle and late segments (101 PNDM calls)


def w_at(cond, i: int, n: int) -> float:
    """lin: 1 -> 2w-1, mean over calls = w. mid: w inside the middle half, 1 outside."""
    if cond.wsched == "lin":
        return 1.0 + (cond.w - 1.0) * 2.0 * i / (n - 1)
    if cond.wsched == "mid":
        return cond.w if n * 0.25 <= i < n * 0.75 else 1.0
    if cond.wsched == "win":
        return cond.w if n * cond.win[0] <= i < n * cond.win[1] else 1.0
    return cond.w


def eta_at(cond, i: int) -> float:
    if cond.eta_seg is None:
        return cond.eta
    return cond.eta_seg[0 if i < SEG[0] else 1 if i < SEG[1] else 2]


def load_ref(name, d_cond):
    if name is None:
        return None
    if name == "smean":  # per-channel mean of the current prediction
        return d_cond.mean(dim=(-1, -2), keepdim=True)
    return torch.load(ROOT / "data" / "reference" / f"ref_{name}.pt").to(d_cond.device)


def parse_cond(cond_id: str) -> Cond:
    """nocfg | cfg_w7.5 | perp_only_w10 | par_only_w10 | apg_w10_eta0_r7.5_b-0.5 (r/b optional)."""
    if cond_id == "nocfg":
        return Cond(cond_id, "cfg", 1.0)
    m = re.fullmatch(r"(cfg|perp_only|par_only)_w([0-9.]+)", cond_id)
    if m:
        return Cond(cond_id, m.group(1), float(m.group(2)))
    m = re.fullmatch(r"eta3_w([0-9.]+)_([0-9.]+)-([0-9.]+)-([0-9.]+)", cond_id)
    if m:
        return Cond(cond_id, "apg", float(m.group(1)), eta_seg=tuple(float(m.group(k)) for k in (2, 3, 4)))
    m = re.fullmatch(r"ref_(silence|mean|smean)_(perp_only|par_only)_w([0-9.]+)", cond_id)
    if m:
        return Cond(cond_id, m.group(2), float(m.group(3)), ref=m.group(1))
    m = re.fullmatch(r"(lin|mid)_(cfg|perp_only)_w([0-9.]+)", cond_id)
    if m:
        return Cond(cond_id, m.group(2), float(m.group(3)), wsched=m.group(1))
    m = re.fullmatch(r"win([0-9.]+)-([0-9.]+)_cfg_w([0-9.]+)", cond_id)
    if m:
        return Cond(cond_id, "cfg", float(m.group(3)), wsched="win", win=(float(m.group(1)), float(m.group(2))))
    m = re.fullmatch(r"resc([0-9.]+)_w([0-9.]+)", cond_id)
    if m:
        return Cond(cond_id, "rescale", float(m.group(2)), eta=float(m.group(1)))
    m = re.fullmatch(r"apg_w([0-9.]+)_eta([0-9.]+)(?:_r([0-9.]+))?(?:_b(-?[0-9.]+))?", cond_id)
    if m:
        return Cond(
            cond_id, "apg", float(m.group(1)), eta=float(m.group(2)),
            r=float(m.group(3)) if m.group(3) else None,
            beta=float(m.group(4)) if m.group(4) else None,
        )
    raise ValueError(f"cannot parse cond_id: {cond_id}")


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_pipeline(model: str = "auffusion/auffusion", device: str = "cuda", dtype=torch.float16):
    from auffusion_pipeline import AuffusionPipeline

    pipe = AuffusionPipeline.from_pretrained(model, dtype=dtype, device=device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def get_latent(prompt_id: str, seed: int, latent_dir: Path) -> torch.Tensor:
    """CLAUDE.md 5.1: CPU generator, saved once and reused by every condition."""
    latent_dir.mkdir(parents=True, exist_ok=True)
    path = latent_dir / f"{prompt_id}__s{seed}.pt"
    if path.exists():
        return torch.load(path)
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(LATENT_SHAPE, generator=g, dtype=torch.float32)
    torch.save(z, path)
    return z


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------

@dataclass
class GenOutput:
    latent: torch.Tensor          # final latent (float32, cpu)
    norm_raw: np.ndarray          # [256, 1024] decoded mel image in [0,1] scale BEFORE clamp, low freq at row 0
    logmel: np.ndarray            # [256, 1024] log-magnitude mel actually fed to the vocoder
    wav: np.ndarray               # float32, 160000 samples, vocoder tanh output (no normalisation)
    steps: list = field(default_factory=list)
    seconds: float = 0.0


@torch.no_grad()
def generate(pipe, prompt: str, latent_init: torch.Tensor, cond: Cond,
             num_inference_steps: int = 100, log_steps: bool = True) -> GenOutput:
    t0 = time.time()
    device = pipe._execution_device
    unet_dtype = pipe.unet.dtype
    use_uncond = not (cond.mode == "cfg" and cond.w == 1.0)  # upstream skips uncond when w <= 1

    embeds = pipe._encode_prompt(prompt, device, 1, use_uncond, None)  # [uncond(zeros), cond]

    sched = pipe.scheduler
    sched.set_timesteps(num_inference_steps, device=device)
    ac = sched.alphas_cumprod  # float32 on cpu (FINDINGS F9)

    z = latent_init.to(device=device, dtype=torch.float32) * sched.init_noise_sigma
    buffer = MomentumBuffer(cond.beta) if (cond.mode == "apg" and cond.beta is not None) else None
    steps = []

    for i, t in enumerate(sched.timesteps):
        zin = torch.cat([z] * 2) if use_uncond else z
        zin = sched.scale_model_input(zin, t).to(unet_dtype)
        eps = pipe.unet(zin, t, encoder_hidden_states=embeds, return_dict=False)[0]

        if use_uncond:
            eps_u, eps_c = eps.chunk(2)  # order (uncond, text): FINDINGS F3
            d_u = eps_to_x0(z, eps_u, ac, t)
            d_c = eps_to_x0(z, eps_c, ac, t)
            log = {} if log_steps else None
            w_i = w_at(cond, i, len(sched.timesteps))
            d_g = guide_x0(d_c, d_u, w_i, mode=cond.mode, eta=eta_at(cond, i), r=cond.r,
                           beta=cond.beta, buffer=buffer, ref=load_ref(cond.ref, d_c), log=log)
            eps_g = x0_to_eps(z, d_g, ac, t).to(torch.float32)
            if log_steps:
                row = {"call_idx": i, "t": int(t), "w": w_i, "norm_d_cond": float(d_c.double().norm())}
                row.update({k: v[0] for k, v in log.items()})
                steps.append(row)
        else:
            eps_g = eps.to(torch.float32)
            if log_steps:
                d_c = eps_to_x0(z, eps_g, ac, t)
                steps.append({"call_idx": i, "t": int(t), "norm_dc": float(d_c.norm())})

        if not torch.isfinite(eps_g).all():
            raise FloatingPointError(f"non-finite guided eps at call {i}, t={int(t)}")
        z = sched.step(eps_g, t, z, return_dict=False)[0]

    norm_raw, logmel, wav = decode(pipe, z)
    return GenOutput(latent=z.detach().cpu(), norm_raw=norm_raw, logmel=logmel, wav=wav,
                     steps=steps, seconds=time.time() - t0)


@torch.no_grad()
def decode(pipe, z: torch.Tensor):
    """Same path as upstream (lines 1000, 1011, 1021-1022) but also returns the pre-clamp image."""
    from auffusion_pipeline import denormalize_spectrogram

    img = pipe.vae.decode((z / pipe.vae.config.scaling_factor).to(pipe.vae.dtype), return_dict=False)[0]
    raw01 = img.float() / 2 + 0.5                      # VaeImageProcessor.denormalize without clamp
    image = raw01.clamp(0, 1)                          # what upstream passes on
    spec = denormalize_spectrogram(image[0])           # flip + channel 0 + rescale to log-mel
    voc_dtype = next(pipe.vocoder.parameters()).dtype
    wav = pipe.vocoder(spec.unsqueeze(0).to(voc_dtype)).squeeze().float()[:AUDIO_LEN]
    norm_raw = torch.flip(raw01[0, 0], [0])            # channel 0, same orientation as spec (low freq at row 0)
    return (norm_raw.cpu().numpy().astype(np.float32),
            spec.float().cpu().numpy(),
            wav.cpu().numpy().astype(np.float32))
