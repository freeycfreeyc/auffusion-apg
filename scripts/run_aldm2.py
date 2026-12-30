"""run_quick.py with AudioLDM 2 in place of Auffusion. Same arguments; use the D:/.../envs/aldm2 python."""
import os, sys
os.environ.setdefault("HF_HOME", "D:/auffusion-apg-data/hf_cache"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
import run_quick as r  # noqa: E402
from src import pipeline_aldm2 as p  # noqa: E402

r.generate, r.get_latent, r.load_pipeline = p.generate, p.get_latent, p.load_pipeline
if "--model" not in sys.argv:
    sys.argv += ["--model", p.MODEL]
if "--steps" not in sys.argv:
    sys.argv += ["--steps", "200"]
if __name__ == "__main__":
    r.torch.backends.cuda.matmul.allow_tf32 = False
    r.main()
