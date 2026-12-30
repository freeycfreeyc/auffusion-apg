"""Step-wise eta, w schedules and projection reference points."""
import torch

from src.guidance import guide_x0
from src.pipeline_apg import eta_at, load_ref, parse_cond, w_at

SHAPE = (2, 4, 32, 128)
DIMS = (-1, -2, -3)


def pair():
    g = torch.Generator().manual_seed(1)
    dc = torch.randn(SHAPE, generator=g, dtype=torch.float64) + 0.5
    return dc, dc + 0.3 * torch.randn(SHAPE, generator=g, dtype=torch.float64)


def test_zero_ref_is_origin():
    dc, du = pair()
    for m in ("perp_only", "par_only"):
        assert torch.equal(guide_x0(dc, du, 15, mode=m), guide_x0(dc, du, 15, mode=m, ref=torch.zeros(1)))


def test_ref_parallel_scales_deviation_from_ref():
    dc, du = pair()
    for ref in (torch.full((1, 4, 1, 1), -0.7, dtype=torch.float64), load_ref("smean", dc)):
        log = {}
        out = guide_x0(dc, du, 15, mode="par_only", ref=ref, log=log)
        k = torch.tensor(log["eff_gain"], dtype=torch.float64).view(-1, 1, 1, 1)
        assert torch.allclose(out - ref, k * (dc - ref), atol=1e-10)
        perp = guide_x0(dc, du, 15, mode="perp_only", ref=ref)
        assert ((perp - dc) * (dc - ref)).sum(dim=DIMS).abs().max() < 1e-7
        assert torch.allclose(out + perp - dc, guide_x0(dc, du, 15, mode="cfg"), atol=1e-10)


def test_smean_parallel_keeps_channel_mean():
    dc, du = pair()
    out = guide_x0(dc, du, 15, mode="par_only", ref=load_ref("smean", dc))
    assert torch.allclose(out.mean(dim=(-1, -2)), dc.mean(dim=(-1, -2)), atol=1e-12)


def test_eta_segments():
    dc, du = pair()
    c = parse_cond("eta3_w15_0-0.5-1")
    assert [eta_at(c, i) for i in (0, 24, 25, 74, 75, 100)] == [0, 0, 0.5, 0.5, 1, 1]
    assert torch.allclose(guide_x0(dc, du, 15, mode="apg", eta=eta_at(c, 0)), guide_x0(dc, du, 15, mode="perp_only"))
    assert torch.allclose(guide_x0(dc, du, 15, mode="apg", eta=eta_at(c, 80)), guide_x0(dc, du, 15, mode="cfg"))


def test_w_schedules():
    n = 101
    lin, mid = parse_cond("lin_cfg_w15"), parse_cond("mid_perp_only_w15")
    v = [w_at(lin, i, n) for i in range(n)]
    assert abs(sum(v) / n - 15) < 1e-9 and v[0] == 1 and v[-1] == 29
    assert w_at(mid, 0, n) == 1 and w_at(mid, 50, n) == 15 and w_at(mid, 100, n) == 1
    assert w_at(parse_cond("cfg_w10"), 3, n) == 10


def test_rescale():
    dc, du = pair()
    assert torch.allclose(guide_x0(dc, du, 15, mode="rescale", eta=0.0), guide_x0(dc, du, 15, mode="cfg"))
    out = guide_x0(dc, du, 15, mode="rescale", eta=1.0)
    assert torch.allclose(out.std(dim=DIMS), dc.std(dim=DIMS))
    assert parse_cond("resc0.7_w15").eta == 0.7


def test_window_schedule():
    n = 200
    mid, win = parse_cond("mid_cfg_w14"), parse_cond("win0.25-0.75_cfg_w14")
    assert [w_at(mid, i, n) for i in range(n)] == [w_at(win, i, n) for i in range(n)]
    early = [w_at(parse_cond("win0.4-1_cfg_w3.5"), i, n) for i in range(n)]
    assert early[:80] == [1.0] * 80 and early[80:] == [3.5] * 120
    late = [w_at(parse_cond("win0-0.75_cfg_w14"), i, n) for i in range(n)]
    assert late[:150] == [14.0] * 150 and late[150:] == [1.0] * 50
