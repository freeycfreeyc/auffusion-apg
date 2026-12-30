"""Where are silence and the average clip relative to the latent origin in AudioLDM 2? (compare with results/refs.json)
Average = mean VAE latent of the 96 unguided C1 clips (their decoded mels re-encoded)."""
import json, os
os.environ.setdefault("HF_HOME", "D:/auffusion-apg-data/hf_cache"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch
from common import ROOT
from diffusers import AutoencoderKL
from src.signal_metrics import LOG_MAX, LOG_MIN

vae = AutoencoderKL.from_pretrained("cvssp/audioldm2", subfolder="vae").to("cuda").eval()


@torch.no_grad()
def enc(logmel):  # [mel, frames] natural log
    x = torch.from_numpy(logmel.T.astype(np.float32))[None, None].to("cuda")
    return (vae.encode(x).latent_dist.mode() * vae.config.scaling_factor)[0].cpu()


F = sorted((ROOT / "runs/C1_aldm2_fp16/mel").glob("*__nocfg__raw.npy")); assert len(F) == 96
Z = torch.stack([enc(np.load(f) * (LOG_MAX - LOG_MIN) + LOG_MIN) for f in F]); sil = enc(np.full((64, 1024), LOG_MIN)); m = Z.mean(0)
cos = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()))
o = dict(n=len(F), clip_norm=float(Z.flatten(1).norm(dim=1).mean()), silence_norm=float(sil.norm()), mean_norm=float(m.norm()), cos_silence_mean=cos(sil, m),
         mean_cos_clip_silence=float(np.mean([cos(z, sil) for z in Z])), silence_channel_mean=sil.mean((1, 2)).tolist(), mean_channel_mean=m.mean((1, 2)).tolist())
(ROOT / "results/refs_aldm2.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
