"""Same measurement as aldm2_refs.py for Auffusion: mean latent of the 96 unguided main-run clips, and silence."""
import json, numpy as np, torch
from common import ROOT
from src.pipeline_apg import load_pipeline  # noqa: F401  (sets the upstream path)
from diffusers import AutoencoderKL
from huggingface_hub import snapshot_download
import glob, os
p = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--auffusion--auffusion/snapshots/*/vae"))[0]
vae = AutoencoderKL.from_pretrained(p).to("cuda").eval()


@torch.no_grad()
def enc(m):
    x = torch.flip(torch.from_numpy(m.astype(np.float32)), [0]).clamp(0, 1)[None].repeat(3, 1, 1)
    return (vae.encode((x[None] * 2 - 1).to("cuda")).latent_dist.mode() * vae.config.scaling_factor)[0].cpu()


F = sorted((ROOT / "runs/main48_20261227_fp16/mel").glob("*__nocfg__raw.npy")); assert len(F) == 96
Z = torch.stack([enc(np.load(f)) for f in F]); s = enc(np.zeros((256, 1024))); m = Z.mean(0)
o = dict(n=96, clip_norm=float(Z.flatten(1).norm(dim=1).mean()), silence_norm=float(s.norm()), mean_norm=float(m.norm()))
(ROOT / "results/refs_auffusion_nocfg.json").write_text(json.dumps(o, indent=1)); print(o)
