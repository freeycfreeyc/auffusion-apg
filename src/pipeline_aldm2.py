"""AudioLDM 2 with the same replaceable guidance as pipeline_apg.py.

The loop mirrors diffusers 0.32.2 AudioLDM2Pipeline.__call__ (DDIM, eta = 0) with one change: the CFG line is
replaced by eps -> D (float64) -> guide_x0 -> D -> eps. scripts/check_aldm2.py compares it with the original.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.guidance import eps_to_x0, guide_x0, x0_to_eps
from src.pipeline_apg import AUDIO_LEN, Cond, GenOutput, eta_at, load_ref, w_at
from src.signal_metrics import LOG_MAX, LOG_MIN

MODEL = "cvssp/audioldm2"
LATENT_SHAPE = (1, 8, 256, 16)  # 10.24 s x 64 mel bins, VAE factor 4


def load_pipeline(model: str = MODEL, device: str = "cuda", dtype=torch.float16):
    from diffusers import AudioLDM2Pipeline

    pipe = AudioLDM2Pipeline.from_pretrained(model, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    assert pipe.scheduler.config.prediction_type == "epsilon"
    return pipe


def get_latent(prompt_id: str, seed: int, latent_dir: Path) -> torch.Tensor:
    d = Path(latent_dir) / "aldm2"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{prompt_id}__s{seed}.pt"
    if not path.exists():
        g = torch.Generator(device="cpu").manual_seed(seed)
        torch.save(torch.randn(LATENT_SHAPE, generator=g, dtype=torch.float32), path)
    return torch.load(path, weights_only=True)


@torch.no_grad()
def generate(pipe, prompt: str, latent_init: torch.Tensor, cond: Cond,
             num_inference_steps: int = 200, log_steps: bool = True) -> GenOutput:
    assert cond.eta_seg is None and cond.beta is None and cond.ref in (None, "smean"), "Auffusion-only condition"
    t0 = time.time()
    device = pipe._execution_device
    use_uncond = not (cond.mode == "cfg" and cond.w == 1.0)
    embeds, mask, gen_embeds = pipe.encode_prompt(prompt, device, 1, use_uncond)
    sched = pipe.scheduler
    sched.set_timesteps(num_inference_steps, device=device)
    ac = sched.alphas_cumprod
    z = latent_init.to(device=device, dtype=torch.float32) * sched.init_noise_sigma
    steps = []
    n = len(sched.timesteps)
    for i, t in enumerate(sched.timesteps):
        zin = sched.scale_model_input(torch.cat([z] * 2) if use_uncond else z, t).to(pipe.unet.dtype)
        eps = pipe.unet(zin, t, encoder_hidden_states=gen_embeds, encoder_hidden_states_1=embeds,
                        encoder_attention_mask_1=mask, return_dict=False)[0]
        if use_uncond:
            eps_u, eps_c = eps.chunk(2)
            d_u, d_c = eps_to_x0(z, eps_u, ac, t), eps_to_x0(z, eps_c, ac, t)
            log = {} if log_steps else None
            w = w_at(cond, i, n)
            d_g = guide_x0(d_c, d_u, w, mode=cond.mode, eta=eta_at(cond, i), r=cond.r, ref=load_ref(cond.ref, d_c), log=log)
            eps_g = x0_to_eps(z, d_g, ac, t).to(torch.float32)
            if log_steps:
                steps.append({"call_idx": i, "t": int(t), "w": w, "norm_d_cond": float(d_c.double().norm()),
                              **{k: v[0] for k, v in log.items()}})
        else:
            eps_g = eps.to(torch.float32)
            if log_steps:
                steps.append({"call_idx": i, "t": int(t), "norm_dc": float(eps_to_x0(z, eps_g, ac, t).norm())})
        if not torch.isfinite(eps_g).all():
            raise FloatingPointError(f"non-finite guided eps at call {i}, t={int(t)}")
        z = sched.step(eps_g, t, z, eta=0.0, return_dict=False)[0]

    logmel = pipe.vae.decode((z / pipe.vae.config.scaling_factor).to(pipe.vae.dtype)).sample  # [1,1,frames,64]
    wav = pipe.mel_spectrogram_to_waveform(logmel)[0, :AUDIO_LEN].numpy().astype(np.float32)
    logmel = logmel[0, 0].float().cpu().numpy().T  # [mel, frames], natural log, as fed to the vocoder
    # stored on the Auffusion [0,1] scale so eval_clips.py reads it unchanged (values outside [0,1] are clipped there)
    norm_raw = ((logmel - LOG_MIN) / (LOG_MAX - LOG_MIN)).astype(np.float32)
    return GenOutput(latent=z.cpu(), norm_raw=norm_raw, logmel=logmel, wav=wav, steps=steps, seconds=time.time() - t0)
