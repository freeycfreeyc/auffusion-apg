"""A0 smoke test: load Auffusion, record code facts (F1, F2, F5, F9), time one generation.

Usage:
    python scripts/smoke_test.py --dtype fp16
    python scripts/smoke_test.py --dtype fp32
Writes results/smoke/smoke_<dtype>.json and results/smoke/smoke_<dtype>.wav
"""
import argparse
import collections
import time

import soundfile as sf
import torch

from common import ROOT, default_device, env_meta, now, parse_dtype, write_json
from src.pipeline_apg import LATENT_SHAPE, SR, get_latent, generate, load_pipeline, parse_cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompt", default="Birds singing sweetly in a blooming garden")
    ap.add_argument("--model", default="auffusion/auffusion")
    args = ap.parse_args()

    device = default_device()
    dtype = parse_dtype(args.dtype)
    out_dir = ROOT / "results" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.time()
    pipe = load_pipeline(args.model, device=device, dtype=dtype)
    load_s = time.time() - t_load

    sched = pipe.scheduler
    sched.set_timesteps(args.steps)
    ts = [int(t) for t in sched.timesteps]
    dups = [t for t, c in collections.Counter(ts).items() if c > 1]

    z0 = get_latent("smoke", 42, ROOT / "latents")
    cond = parse_cond("cfg_w7.5")

    # warm-up run (not timed) then timed run
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    generate(pipe, args.prompt, z0, cond, num_inference_steps=min(args.steps, 5), log_steps=False)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = generate(pipe, args.prompt, z0, cond, num_inference_steps=args.steps, log_steps=True)
    if device == "cuda":
        torch.cuda.synchronize()
    gen_s = time.time() - t0

    sf.write(out_dir / f"smoke_{args.dtype}.wav", out.wav, SR, subtype="FLOAT")
    first5 = [{k: s[k] for k in ("call_idx", "t", "norm_dc", "norm_diff_raw", "c")} for s in out.steps[:5]]

    report = {
        "time": now(),
        "env": env_meta(),
        "device": device,
        "dtype": args.dtype,
        "load_seconds": round(load_s, 1),
        "seconds_per_sample": round(gen_s, 2),
        "steps": args.steps,
        "gpu_peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
        "F1_prediction_type": sched.config.prediction_type,
        "F2_scheduler": type(sched).__name__,
        "F2_num_model_calls": len(ts),
        "F2_first_timesteps": ts[:6],
        "F2_duplicates": dups,
        "F5_latent_shape": list(LATENT_SHAPE),
        "F5_unet_dtype": str(pipe.unet.dtype),
        "F9_alphas_cumprod": f"{sched.alphas_cumprod.dtype} on {sched.alphas_cumprod.device}",
        "first5_steps": first5,
        "any_nan": bool(not torch.isfinite(out.latent).all()),
        "wav_peak": float(abs(out.wav).max()),
    }
    write_json(out_dir / f"smoke_{args.dtype}.json", report)
    print({k: report[k] for k in ("dtype", "seconds_per_sample", "gpu_peak_mem_gb", "F1_prediction_type",
                                  "F2_num_model_calls", "F2_duplicates", "any_nan")})
    est = report["seconds_per_sample"]
    print(f"[estimate] quick run 144 samples ~= {144 * est / 60:.0f} min at {args.dtype}")


if __name__ == "__main__":
    main()
