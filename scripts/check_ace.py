"""Checks before experiment K: patched guidance = original pipeline, repeatability, and the no-guidance limit."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline_ace import generate, get_latent, load_pipeline, parse_cond  # noqa: E402
P = "This is an instrumental piece with a calm piano melody, soft strings and a slow tempo."
rel = lambda a, b: float((a - b).norm() / b.norm())
pipe = load_pipeline(); z = get_latent(pipe, 42, "check"); N = 20
f = lambda c, **k: generate(pipe, P, z, parse_cond(c), steps=N, decode=False, **k).latent
apg = f("aceapg_w7"); ref = f("aceapg_w7", patch=False)
print("aceapg patched vs original:", rel(apg, ref)); assert rel(apg, ref) < 1e-6
print("repeat (determinism):", rel(f("aceapg_w7"), apg))
no = f("nocfg"); print("cfg_w1.0001 vs nocfg:", rel(f("cfg_w1.0001"), no)); print("win1-1 vs nocfg (batch of 2 vs 1):", rel(f("win1-1_cfg_w7"), no))
print("size of the effects: cfg7 vs nocfg", rel(f("cfg_w7"), no), " aceproj vs cfg7", rel(f("aceproj_w7"), f("cfg_w7")), " aceapg vs cfg7", rel(apg, f("cfg_w7")))
print("GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
