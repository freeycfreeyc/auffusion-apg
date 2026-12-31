"""Regenerate the clips of an ACE-Step run that overflow in fp16, with the diffusion transformer computed in fp32
(same noise, same settings, same weights: stored in fp16 and widened layer by layer; everything else stays fp16).

Usage (acestep env): python scripts/fix_ace_nonfinite.py <run_id> [--controls key ...]
Failed clips go into the run folder and are listed in meta_fp32.json. Controls (clips that were finite in fp16) go to
runs/<run_id>_fp32ctl, so that the size of the dtype change itself can be measured.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from src.pipeline_ace import generate, get_latent, parse_cond  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("run_id"); ap.add_argument("--controls", nargs="*", default=[]); a = ap.parse_args()
D = R / "runs" / a.run_id; m = json.loads((D / "meta.json").read_text(encoding="utf-8")); C = R / "runs" / f"{a.run_id}_fp32ctl"
P = {p["id"]: p["text"] for p in json.loads((R / m["config"]["prompts"]).read_text(encoding="utf-8"))}
from src.pipeline_ace import load_pipeline  # noqa: E402
pipe = load_pipeline(); T = pipe.transformer; H, F = torch.float16, torch.float32
big = [m for m in T.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.ConvTranspose1d))]
T.to(F)  # norms and loose parameters stay in fp32
for b in big:
    b.to(H); b.register_forward_pre_hook(lambda m, x: m.to(F) and None); b.register_forward_hook(lambda m, x, y: m.to(H) and None)
cast = lambda v, d: v.to(d) if torch.is_tensor(v) and v.is_floating_point() else v
T.register_forward_pre_hook(lambda m, x, k: (tuple(cast(v, F) for v in x), {n: cast(v, F) for n, v in k.items()}), with_kwargs=True)
T.register_forward_hook(lambda m, x, y: tuple(cast(v, H) for v in y) if isinstance(y, tuple) else type(y)(**{n: cast(v, H) for n, v in y.items()}))
type(T).dtype = property(lambda self: H)  # the pipeline keeps its latents in fp16, as in the main run
sr, log = pipe.vae.config.sampling_rate, []
for k in a.controls + [f["key"] for f in m["failures"]]:
    ctl = k in a.controls; o = C if ctl else D; (o / "wav").mkdir(parents=True, exist_ok=True)
    f = o / "wav" / f"{k}.wav"
    if f.exists():
        continue
    p, s, c = k.split("__", 2); t = time.time()
    g = generate(pipe, P[p], get_latent(pipe, int(s[1:]), p), parse_cond(c), m["config"]["steps"])
    if not ctl:
        sf.write(D / "wav48" / f"{k}.flac", g.wav, sr, subtype="PCM_24")
        if g.steps:
            import csv
            with open(D / "steps" / f"{k}.csv", "w", newline="") as h:
                w = csv.DictWriter(h, list(g.steps[0])); w.writeheader(); w.writerows(g.steps)
    x = torchaudio.functional.resample(torch.from_numpy(g.wav.mean(1)), sr, 16000).numpy()
    e = None
    if ctl:
        y = sf.read(D / "wav" / f"{k}.wav", dtype="float32")[0]; e = float(np.linalg.norm(x - y) / np.linalg.norm(x))
    sf.write(f, x, 16000, subtype="FLOAT"); log.append(dict(key=k, control=ctl, rel_diff_fp16=e))
    print(k, "control" if ctl else "fixed", e, round(time.time() - t), "s", flush=True)
    q = D / "meta_fp32.json"; old = json.loads(q.read_text()) if q.exists() else []
    q.write_text(json.dumps([r for r in old if r["key"] != k] + [log[-1]], indent=1))
