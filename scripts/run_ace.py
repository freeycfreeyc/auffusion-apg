"""Generate one run with ACE-Step 1.5 base. Resumable: finished clips are skipped.

Usage (acestep env): python scripts/run_ace.py <run_id> <prompts.json> --seeds 42 123 --conds nocfg cfg_w7 ...
Writes runs/<run_id>/wav (16 kHz mono, for scoring), wav48 (48 kHz stereo flac), steps, meta.json
"""
import argparse, csv, json, sys, time, traceback
import soundfile as sf, torch, torchaudio
from common import ROOT, config_hash, env_meta, now, write_json
from src.pipeline_ace import MODEL, SECONDS, generate, get_latent, load_pipeline, parse_cond

ap = argparse.ArgumentParser()
ap.add_argument("run_id"); ap.add_argument("prompts"); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
ap.add_argument("--conds", nargs="+", required=True); ap.add_argument("--steps", type=int, default=50)
a = ap.parse_args()
P = json.loads((ROOT / a.prompts).read_text(encoding="utf-8")); C = [parse_cond(c) for c in a.conds]
cfg = dict(prompts=a.prompts, ids=[p["id"] for p in P], seeds=a.seeds, conds=a.conds, steps=a.steps, model=MODEL, seconds=SECONDS, dtype="fp16")
R = ROOT / "runs" / a.run_id; M = R / "meta.json"
if M.exists() and json.loads(M.read_text(encoding="utf-8"))["config_hash"] != config_hash(cfg):
    raise SystemExit("run_id exists with a different config")
for s in ("wav", "wav48", "steps"):
    (R / s).mkdir(parents=True, exist_ok=True)
meta = dict(run_id=a.run_id, config=cfg, config_hash=config_hash(cfg), env=env_meta(), start=now(), end=None, n_done=0, n_skipped=0, failures=[], seconds=[])
write_json(M, meta); pipe = load_pipeline()
jobs = [(s, p, c) for s in a.seeds for p in P for c in C]
for k, (s, p, c) in enumerate(jobs, 1):
    key = f"{p['id']}__s{s}__{c.cond_id}"; f = R / "wav" / f"{key}.wav"
    if f.exists():
        meta["n_skipped"] += 1; continue
    try:
        o = generate(pipe, p["text"], get_latent(pipe, s, p["id"]), c, a.steps)
        sf.write(R / "wav48" / f"{key}.flac", o.wav, pipe.vae.config.sampling_rate, subtype="PCM_24")
        if o.steps:
            with open(R / "steps" / f"{key}.csv", "w", newline="") as h:
                w = csv.DictWriter(h, list(o.steps[0])); w.writeheader(); w.writerows(o.steps)
        x = torchaudio.functional.resample(torch.from_numpy(o.wav.mean(1)), pipe.vae.config.sampling_rate, 16000)
        sf.write(f, x.numpy(), 16000, subtype="FLOAT")  # last = completion marker
        meta["n_done"] += 1; meta["seconds"].append(round(o.seconds, 2))
    except Exception as e:
        meta["failures"].append(dict(key=key, error=repr(e), trace=traceback.format_exc()[-1500:])); print("[FAIL]", key, repr(e), flush=True)
    if k % 20 == 0:
        print(f"[{k}/{len(jobs)}] {key} {meta['seconds'][-1] if meta['seconds'] else 0}s", flush=True); write_json(M, meta)
meta["end"] = now(); write_json(M, meta)
print("done", meta["n_done"], "skipped", meta["n_skipped"], "failed", len(meta["failures"]))
sys.exit(1 if meta["failures"] else 0)
