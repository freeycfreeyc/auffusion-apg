"""Quick pilot run for the proposal: CFG sweep + projection-only APG + parallel-only.

Usage:
    python scripts/run_quick.py --dtype fp16                 # default 8 prompts x 2 seeds x 9 conditions = 144
    python scripts/run_quick.py --dtype fp16 --seeds 42      # half size if time is short
    python scripts/run_quick.py --run_id <existing> ...      # resume: finished samples are skipped

Order: seed-major, so the first seed finishes all conditions before the second starts
(partial results are already usable).
Outputs (runs/<run_id>/): wav/<key>.wav, mel/<key>__raw.npy, steps/<key>.csv, meta.json
"""
import argparse
import csv
import json
import time
import traceback
from datetime import datetime

import numpy as np
import soundfile as sf
import torch

from common import ROOT, config_hash, default_device, env_meta, now, parse_dtype, write_json
from src.pipeline_apg import SR, generate, get_latent, load_pipeline, parse_cond

DEFAULT_CONDS = [
    "nocfg", "cfg_w3", "cfg_w5", "cfg_w7.5", "cfg_w10", "cfg_w15",
    "perp_only_w10", "perp_only_w15", "par_only_w10",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="prompts/quick.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--conds", nargs="+", default=DEFAULT_CONDS)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="only first N prompts (debug)")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--model", default="auffusion/auffusion")
    args = ap.parse_args()

    prompts = json.loads((ROOT / args.prompts).read_text())
    if args.limit:
        prompts = prompts[: args.limit]
    conds = [parse_cond(c) for c in args.conds]

    cfg = {"prompts": args.prompts, "prompt_ids": [p["id"] for p in prompts], "seeds": args.seeds,
           "conds": args.conds, "dtype": args.dtype, "steps": args.steps, "model": args.model}
    chash = config_hash(cfg)
    run_id = args.run_id or f"quick_{datetime.now():%Y%m%d-%H%M}_{args.dtype}"
    run_dir = ROOT / "runs" / run_id
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["config_hash"] != chash:
            raise SystemExit(f"run_id {run_id} exists with a different config; use a new --run_id")
    for sub in ("wav", "mel", "steps"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    meta = {"run_id": run_id, "config": cfg, "config_hash": chash, "env": env_meta(),
            "start": now(), "end": None, "n_done": 0, "n_skipped": 0, "failures": [], "seconds": []}
    write_json(meta_path, meta)

    device = default_device()
    pipe = load_pipeline(args.model, device=device, dtype=parse_dtype(args.dtype))

    jobs = [(s, c, p) for s in args.seeds for c in conds for p in prompts]
    t_start = time.time()
    for k, (seed, cond, p) in enumerate(jobs, 1):
        key = f"{p['id']}__s{seed}__{cond.cond_id}"
        wav_path = run_dir / "wav" / f"{key}.wav"
        if wav_path.exists():
            meta["n_skipped"] += 1
            continue
        try:
            z0 = get_latent(p["id"], seed, ROOT / "latents")
            out = generate(pipe, p["text"], z0, cond, num_inference_steps=args.steps, log_steps=True)
            np.save(run_dir / "mel" / f"{key}__raw.npy", out.norm_raw)
            if out.steps:
                with open(run_dir / "steps" / f"{key}.csv", "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(out.steps[0].keys()))
                    wr.writeheader()
                    wr.writerows(out.steps)
            sf.write(wav_path, out.wav, SR, subtype="FLOAT")  # written last = completion marker
            meta["n_done"] += 1
            meta["seconds"].append(round(out.seconds, 2))
        except Exception as e:  # record and continue (CLAUDE.md rule 9)
            meta["failures"].append({"key": key, "error": repr(e), "trace": traceback.format_exc()[-1500:]})
            print(f"[FAIL] {key}: {e!r}")
        elapsed = time.time() - t_start
        done = meta["n_done"]
        eta_min = (elapsed / max(done, 1)) * (len(jobs) - k) / 60
        last = meta["seconds"][-1] if meta["seconds"] else 0.0
        print(f"[{k}/{len(jobs)}] {key}  {last:.1f}s  ETA ~{eta_min:.0f} min", flush=True)
        if k % 10 == 0:
            write_json(meta_path, meta)

    meta["end"] = now()
    write_json(meta_path, meta)
    n_fail = len(meta["failures"])
    print(f"done: {meta['n_done']} new, {meta['n_skipped']} skipped, {n_fail} failed -> {run_dir}")
    if n_fail > 0.05 * len(jobs):
        print("WARNING: failure rate > 5% - stop and report (CLAUDE.md 11)")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    main()
