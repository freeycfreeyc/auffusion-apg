"""CFG / APG guidance in x0 (denoised, "D") space.

Implements CLAUDE.md section 7.1-7.3. All projection math runs in float64.
Norms and inner products are taken per sample over (C, H, W).
"""
from __future__ import annotations

from typing import Optional

import torch

DIMS = (-1, -2, -3)


class MomentumBuffer:
    """Reference implementation from the APG paper (Algorithm 1)."""

    def __init__(self, momentum: float):
        self.momentum = momentum
        self.running_average = 0

    def update(self, update_value: torch.Tensor) -> None:
        new_average = self.momentum * self.running_average
        self.running_average = update_value + new_average


def project(v0: torch.Tensor, v1: torch.Tensor):
    """Split v0 into components parallel / orthogonal to v1 (per sample, float64)."""
    dtype = v0.dtype
    v0, v1 = v0.double(), v1.double()
    v1 = torch.nn.functional.normalize(v1, dim=DIMS)
    v0_parallel = (v0 * v1).sum(dim=DIMS, keepdim=True) * v1
    v0_orthogonal = v0 - v0_parallel
    return v0_parallel.to(dtype), v0_orthogonal.to(dtype)


def _per_sample(x: torch.Tensor) -> list:
    return [float(v) for v in x.reshape(x.shape[0], -1)[:, 0]]


def guide_x0(
    d_cond: torch.Tensor,
    d_uncond: torch.Tensor,
    w: float,
    *,
    mode: str,
    eta: float = 0.0,
    r: Optional[float] = None,
    beta: Optional[float] = None,
    buffer: Optional[MomentumBuffer] = None,
    ref: Optional[torch.Tensor] = None,
    log: Optional[dict] = None,
) -> torch.Tensor:
    """Return guided D.

    mode:
      "cfg"       : d_uncond + w * (d_cond - d_uncond)
      "apg"       : momentum -> norm threshold -> projection, update = perp + eta * par
      "par_only"  : update = parallel component only (no momentum / threshold)
      "rescale"   : CFG, then match the std of D to d_cond (Lin et al., 2024), mixed with weight eta
      "perp_only" : update = orthogonal component only (no momentum / threshold)
    ref: reference point m of the projection (broadcastable to D). The parallel direction is
         d_cond - m instead of d_cond; None means the latent origin (the APG paper).
    log: if a dict is given, it is filled with per-sample lists of step statistics
         (CLAUDE.md section 7.6).
    """
    if mode not in ("cfg", "apg", "par_only", "perp_only", "rescale"):
        raise ValueError(f"unknown mode: {mode}")
    out_dtype = d_cond.dtype
    dc = d_cond.double()
    du = d_uncond.double()

    diff_raw = dc - du
    diff = diff_raw
    clipped = torch.zeros(dc.shape[0], dtype=torch.bool, device=dc.device)

    if mode == "apg":
        if beta is not None:
            if buffer is None:
                raise ValueError("beta given but no MomentumBuffer passed")
            buffer.update(diff)
            diff = buffer.running_average
        if r is not None:
            n = diff.norm(p=2, dim=DIMS, keepdim=True)
            scale = torch.clamp(r / n, max=1.0)
            clipped = (n.flatten() > r)
            diff = diff * scale

    # projection onto d_cond - ref (computed for every mode so it can be logged)
    base = dc if ref is None else dc - ref.double()
    u = torch.nn.functional.normalize(base, dim=DIMS)
    par = (diff * u).sum(dim=DIMS, keepdim=True) * u
    perp = diff - par

    if mode == "cfg":
        guided = du + w * diff_raw
        eta_eff = 1.0
    elif mode == "rescale":
        g = du + w * diff_raw
        k = dc.std(dim=DIMS, keepdim=True) / g.std(dim=DIMS, keepdim=True)
        guided = g * (eta * k + 1.0 - eta)
        eta_eff = 1.0
    elif mode == "apg":
        guided = dc + (w - 1.0) * (perp + eta * par)
        eta_eff = eta
    elif mode == "par_only":
        guided = dc + (w - 1.0) * par
        eta_eff = 1.0
    else:  # perp_only
        guided = dc + (w - 1.0) * perp
        eta_eff = 0.0

    if log is not None:
        dot = (diff * base).sum(dim=DIMS)
        dc_sq = (base * base).sum(dim=DIMS)
        norm_dc = dc_sq.sqrt()  # norm of d_cond - ref when ref is given
        norm_diff = diff.norm(p=2, dim=DIMS)
        c = dot / dc_sq
        log["norm_dc"] = norm_dc.tolist()
        log["norm_du"] = du.norm(p=2, dim=DIMS).tolist()
        log["norm_diff_raw"] = diff_raw.norm(p=2, dim=DIMS).tolist()
        log["norm_diff"] = norm_diff.tolist()
        log["c"] = c.tolist()
        log["cos"] = (dot / (norm_diff * norm_dc)).tolist()
        log["par_ratio"] = (par.norm(p=2, dim=DIMS) / norm_diff).tolist()
        log["eff_gain"] = (1.0 + (w - 1.0) * eta_eff * c).tolist()
        log["clipped"] = clipped.int().tolist()

    return guided.to(out_dtype)


# ---------------------------------------------------------------------------
# epsilon <-> D conversion (CLAUDE.md section 7.4, valid for prediction_type == "epsilon")
# ---------------------------------------------------------------------------

def alpha_sigma(alphas_cumprod: torch.Tensor, t: int):
    abar = alphas_cumprod[int(t)].double()
    return abar.sqrt(), (1.0 - abar).sqrt()


def eps_to_x0(z_t: torch.Tensor, eps: torch.Tensor, alphas_cumprod: torch.Tensor, t: int) -> torch.Tensor:
    a, s = alpha_sigma(alphas_cumprod, t)
    a, s = a.to(z_t.device), s.to(z_t.device)
    return (z_t.double() - s * eps.double()) / a


def x0_to_eps(z_t: torch.Tensor, x0: torch.Tensor, alphas_cumprod: torch.Tensor, t: int) -> torch.Tensor:
    a, s = alpha_sigma(alphas_cumprod, t)
    a, s = a.to(z_t.device), s.to(z_t.device)
    return (z_t.double() - a * x0.double()) / s
