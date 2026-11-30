"""T7 end-to-end sanity (CLAUDE.md 7.7), must run in fp32.

Same initial latent ->
  (a) upstream AuffusionPipeline.__call__ with guidance_scale=w
  (b) our wrapper, mode="cfg"
  (c) our wrapper, mode="apg", eta=1, r=None, beta=None
Final latents must agree: max |a-b|, |a-c| < 1e-4.

Usage: python scripts/sanity_t7.py            (100 steps, ~3 generations)
"""
import argparse

import torch

from common import ROOT, default_device, env_meta, now, write_json
from src.pipeline_apg import Cond, generate, get_latent, load_pipeline

TOL = 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--w", type=float, default=7.5)
    ap.add_argument("--prompt", default="A dog barks repeatedly")
    ap.add_argument("--model", default="auffusion/auffusion")
    args = ap.parse_args()

    device = default_device()
    pipe = load_pipeline(args.model, device=device, dtype=torch.float32)
    z0 = get_latent("t7", 42, ROOT / "latents")

    captured = {}

    def cb(i, t, latents):
        captured["z"] = latents.detach().float().cpu().clone()

    pipe(prompt=args.prompt, latents=z0.clone().to(device), guidance_scale=args.w,
         num_inference_steps=args.steps, callback=cb, callback_steps=1)
    z_up = captured["z"]

    z_cfg = generate(pipe, args.prompt, z0, Cond("cfg", "cfg", args.w), args.steps, log_steps=False).latent
    z_apg = generate(pipe, args.prompt, z0, Cond("apg_eta1", "apg", args.w, eta=1.0), args.steps,
                     log_steps=False).latent

    d_cfg = (z_up - z_cfg).abs().max().item()
    d_apg = (z_up - z_apg).abs().max().item()
    passed = d_cfg < TOL and d_apg < TOL
    report = {"time": now(), "env": env_meta(), "steps": args.steps, "w": args.w,
              "max_abs_upstream_vs_cfg": d_cfg, "max_abs_upstream_vs_apg_eta1": d_apg,
              "latent_abs_max": z_up.abs().max().item(), "tol": TOL, "passed": passed}
    write_json(ROOT / "results" / "sanity" / "t7.json", report)
    print(report)
    if not passed:
        raise SystemExit("T7 FAILED - stop and report (CLAUDE.md 11)")
    print("T7 PASSED")


if __name__ == "__main__":
    main()
