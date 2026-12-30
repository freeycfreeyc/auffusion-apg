"""End-to-end check: our loop with mode=cfg must reproduce the diffusers pipeline. Exits 1 on mismatch."""
import json, os, sys
os.environ.setdefault("HF_HOME", "D:/auffusion-apg-data/hf_cache"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch
from common import ROOT
from src import pipeline_aldm2 as p
from src.pipeline_apg import parse_cond

pipe = p.load_pipeline(); text = "A dog barks repeatedly"; z0 = p.get_latent("sd1", 42, ROOT / "latents"); o = {}
for w in (3.5, 7.0):
    ref = pipe(text, latents=z0.clone().to("cuda", torch.float16), guidance_scale=w, num_inference_steps=100, audio_length_in_s=10.0, output_type="latent").audios.float().cpu()
    out = p.generate(pipe, text, z0, parse_cond(f"cfg_w{w}"), num_inference_steps=100)
    o[f"w{w}"] = dict(latent_rel_diff=float((out.latent - ref).norm() / ref.norm()), seconds_100=round(out.seconds, 1), peak=float(np.abs(out.wav).max()),
                      logmel_min=float(out.logmel.min()), logmel_max=float(out.logmel.max()), shape=list(out.logmel.shape), n=len(out.wav))
o["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
d = ROOT / "results" / "sanity"; d.mkdir(parents=True, exist_ok=True); (d / "aldm2_check.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
sys.exit(int(max(o[k]["latent_rel_diff"] for k in ("w3.5", "w7.0")) > 0.05))
