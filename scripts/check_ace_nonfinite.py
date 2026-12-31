"""Where do the 8 non-finite K1 clips come from? Diffusion (latent) or decoder; and does fp32 decoding change finite clips?"""
import json, sys, torch
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from src.pipeline_ace import generate, get_latent, load_pipeline, parse_cond  # noqa: E402
P = {p["id"]: p["text"] for p in json.loads((R / "prompts/music96.json").read_text(encoding="utf-8"))}
bad = [f["key"] for f in json.loads((R / "runs/K1_ace_music/meta.json").read_text(encoding="utf-8"))["failures"]]
good = ["K15__s42__cfg_w7", "K17__s42__cfg_w7", "K58__s42__cfg_w7", "K61__s123__aceapg_w7"]
pipe = load_pipeline(); L = {}
for k in bad + good:
    p, s, c = k.split("__", 2); s = int(s[1:])
    try:
        L[k] = generate(pipe, P[p], get_latent(pipe, s, p), parse_cond(c), decode=False).latent
        print(k, "latent finite, max", round(float(L[k].abs().max()), 2), flush=True)
    except FloatingPointError:
        print(k, "LATENT non-finite", flush=True)
pipe.remove_all_hooks(); vae = pipe.vae.to("cuda"); O = {}
for dt in (torch.float16, torch.float32):
    vae.to(dtype=dt)
    for k, z in L.items():
        with torch.no_grad():
            O[k, dt] = vae.decode(z.transpose(1, 2).to("cuda", dt)).sample.float().cpu()
for k in L:
    a, b = O[k, torch.float16], O[k, torch.float32]
    print(k, "bad" if k in bad else "good", "fp16 finite", bool(a.isfinite().all()), "n", int((~a.isfinite()).sum()), "fp32 finite", bool(b.isfinite().all()),
          "peak32", round(float(b.abs().max()), 3), "rel diff", float((a - b).norm() / b.norm()))
