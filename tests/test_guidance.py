"""CLAUDE.md 7.7 T1-T6 (T7 is the end-to-end script scripts/sanity_t7.py)."""
import torch
from diffusers import PNDMScheduler

from src.guidance import MomentumBuffer, eps_to_x0, guide_x0, x0_to_eps

SHAPE = (4, 4, 32, 128)
DIMS = (-1, -2, -3)


def _pair(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    dc = torch.randn(SHAPE, generator=g, dtype=dtype)
    du = dc + 0.3 * torch.randn(SHAPE, generator=g, dtype=dtype)
    return dc, du


def test_t1_cfg_equivalence():
    dc, du = _pair()
    for w in (1.0, 3.0, 7.5, 15.0):
        a = guide_x0(dc, du, w, mode="cfg")
        b = guide_x0(dc, du, w, mode="apg", eta=1.0, r=None, beta=None)
        assert (a - b).abs().max().item() < 1e-6 * max(1.0, w)


def test_t2_orthogonality():
    dc, du = _pair(dtype=torch.float64)
    w = 10.0
    out = guide_x0(dc, du, w, mode="perp_only")
    update = (out - dc) / (w - 1.0)
    dot = (update * dc).sum(dim=DIMS)
    rel = dot.abs() / (update.norm(p=2, dim=DIMS) * dc.norm(p=2, dim=DIMS))
    assert rel.max().item() < 1e-8


def test_t2b_parallel_plus_perp_is_cfg():
    dc, du = _pair(dtype=torch.float64)
    w = 7.5
    par = guide_x0(dc, du, w, mode="par_only") - dc
    perp = guide_x0(dc, du, w, mode="perp_only") - dc
    cfg = guide_x0(dc, du, w, mode="cfg") - dc
    assert (par + perp - cfg).abs().max().item() < 1e-10


def test_t3_roundtrip_real_alphas():
    s = PNDMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                      num_train_timesteps=1000, skip_prk_steps=True, set_alpha_to_one=False,
                      steps_offset=1)
    ac = s.alphas_cumprod
    g = torch.Generator().manual_seed(1)
    z = torch.randn(SHAPE, generator=g)
    eps = torch.randn(SHAPE, generator=g)
    worst = 0.0
    for t in range(1000):
        d = eps_to_x0(z, eps, ac, t)
        eps2 = x0_to_eps(z, d, ac, t)
        rel = ((eps2 - eps.double()).norm() / eps.double().norm()).item()
        worst = max(worst, rel)
    assert worst < 1e-5, worst


def test_t4_norm_threshold():
    dc, du = _pair()
    diff_norm = (dc - du).double().norm(p=2, dim=DIMS)
    r = float(diff_norm.median())
    log = {}
    guide_x0(dc, du, 10.0, mode="apg", eta=1.0, r=r, log=log)
    for n_raw, n_after, cl in zip(log["norm_diff_raw"], log["norm_diff"], log["clipped"]):
        assert n_after <= r + 1e-6
        if n_raw < r:
            assert abs(n_after - n_raw) < 1e-9 and cl == 0


def test_t5_momentum():
    dc, du = _pair()
    a = guide_x0(dc, du, 10.0, mode="apg", eta=0.0, beta=0.0, buffer=MomentumBuffer(0.0))
    b = guide_x0(dc, du, 10.0, mode="apg", eta=0.0)
    assert (a - b).abs().max().item() < 1e-6

    buf = MomentumBuffer(-0.5)
    d1, d2 = (dc - du).double(), (0.5 * dc - du).double()
    guide_x0(dc, du, 10.0, mode="apg", beta=-0.5, buffer=buf)
    guide_x0(0.5 * dc, du, 10.0, mode="apg", beta=-0.5, buffer=buf)
    expected = d2 + (-0.5) * d1
    assert (buf.running_average - expected).abs().max().item() < 1e-6


def test_t6_batch_independence():
    dc, du = _pair()
    for mode in ("cfg", "apg", "par_only", "perp_only"):
        kw = dict(mode=mode, eta=0.0, r=5.0) if mode == "apg" else dict(mode=mode)
        full = guide_x0(dc, du, 10.0, **kw)
        single = guide_x0(dc[2:3], du[2:3], 10.0, **kw)
        assert (full[2:3] - single).abs().max().item() < 1e-6
