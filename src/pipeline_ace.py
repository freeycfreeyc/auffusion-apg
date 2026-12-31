"""ACE-Step 1.5 base (flow matching, music) with replaceable guidance.

The diffusers AceStepPipeline is used unchanged. Its guidance call, `normalized_guidance(v_cond, v_uncond, ...)`, is
replaced by a function that returns the guided velocity for one condition. Steps with w = 1 return v_cond.

Conditions (guidance is applied to the velocity; `win` limits it to calls in [a*n, b*n), as in pipeline_apg.py):
  nocfg | cfg_w7        plain CFG. Linear, so identical in velocity and x0 space
  aceapg_w7             the model's own default: momentum -0.75, norm limit 2.5, projection per channel over time
  aceproj_w7            the projection of aceapg only (no momentum, no norm limit)
  win0.25-1_<any of the above>
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

MODEL = "D:/auffusion-apg-data/acestep15_base_fp16"
SECONDS = 10.0
MODES = ("cfg", "aceapg", "aceproj")


@dataclass
class AceCond:
    cond_id: str
    mode: str
    w: float
    win: tuple = (0.0, 1.0)


def parse_cond(c: str) -> AceCond:
    if c == "nocfg":
        return AceCond(c, "cfg", 1.0)
    m = re.fullmatch(r"(?:win([0-9.]+)-([0-9.]+)_)?(cfg|aceapg|aceproj)_w([0-9.]+)", c)
    if not m:
        raise ValueError(f"cannot parse cond_id: {c}")
    return AceCond(c, m.group(3), float(m.group(4)), (float(m.group(1) or 0), float(m.group(2) or 1)))


class Guide:
    """Stands in for diffusers' normalized_guidance during one generation."""

    def __init__(self, cond: AceCond, n: int, original):
        self.c, self.n, self.i, self.orig, self.steps = cond, n, 0, original, []

    def __call__(self, pred_cond, pred_uncond, momentum_buffer=None, **kw):
        c, i = self.c, self.i
        self.i += 1
        on = self.n * c.win[0] <= i < self.n * c.win[1]
        vc, vu = pred_cond.double(), pred_uncond.double()
        d = vc - vu
        par = (d * vc).sum(1, keepdim=True) / (vc * vc).sum(1, keepdim=True) * vc
        self.steps.append(dict(call_idx=i, w=c.w if on else 1.0, norm_vc=float(vc.norm()), norm_diff=float(d.norm()),
                               par_ratio=float(par.norm() / d.norm()), cos=float((d * vc).sum() / d.norm() / vc.norm())))
        if not on:
            return pred_cond
        if c.mode == "cfg":
            return (vu + c.w * d).to(pred_cond.dtype)
        if c.mode == "aceproj":
            return (vc + (c.w - 1) * (d - par)).to(pred_cond.dtype)
        return self.orig(pred_cond=pred_cond, pred_uncond=pred_uncond, momentum_buffer=momentum_buffer,
                         **{**kw, "guidance_scale": c.w - 1.0})


@dataclass
class AceOutput:
    wav: np.ndarray  # stereo float32 [n, 2] at 48 kHz, peak -1 dBFS (set by the pipeline)
    latent: Optional[torch.Tensor] = None
    steps: list = field(default_factory=list)
    seconds: float = 0.0


def load_pipeline(model: str = MODEL, dtype=torch.float16):
    from diffusers import AceStepPipeline

    pipe = AceStepPipeline.from_pretrained(model, torch_dtype=dtype)
    assert not pipe.is_turbo
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def get_latent(pipe, seed: int, key: str) -> torch.Tensor:
    """Same noise for every condition of a prompt and seed; prompts get different noise."""
    import zlib

    g = torch.Generator("cpu").manual_seed(seed * 1_000_003 + zlib.crc32(key.encode()) % 1_000_003)
    return torch.randn((1, math.ceil(SECONDS * pipe.latents_per_second), pipe.transformer.config.audio_acoustic_hidden_dim), generator=g)


@torch.no_grad()
def generate(pipe, prompt: str, z0: torch.Tensor, cond: AceCond, steps: int = 50, patch: bool = True, decode: bool = True) -> AceOutput:
    import sys

    mod = sys.modules[type(pipe).__module__]
    orig, t0 = mod.normalized_guidance, time.time()
    g = Guide(cond, steps, orig)
    off = cond.mode == "cfg" and cond.w == 1.0
    if patch:
        mod.normalized_guidance = g
    try:
        # guidance_scale only switches the unconditional pass on; the scale itself comes from Guide
        out = pipe(prompt=prompt, lyrics="[Instrumental]", audio_duration=SECONDS, num_inference_steps=steps,
                   guidance_scale=1.0 if off else (7.0 if patch else cond.w), latents=z0.clone(),
                   output_type="pt" if decode else "latent").audios
    finally:
        mod.normalized_guidance = orig
    assert not patch or off or g.i == steps, (g.i, steps)
    out = torch.as_tensor(out).float().cpu()
    if not torch.isfinite(out).all():
        raise FloatingPointError("non-finite output")
    return AceOutput(wav=out[0].T.numpy() if decode else None, latent=None if decode else out, steps=g.steps, seconds=time.time() - t0)
