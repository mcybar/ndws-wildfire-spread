"""E-arch: exploratory architectures, CPU, synthetic canvases.

inputs are real Warp.inputs canvases (theta = 0, north-up) built from synthetic raw tiles, so channel layout,
the 1/4 wind scale and the validity channel are exactly what training feeds the models.
interface assumptions (black-box where possible):
- FilmUNet: the wind embedding MLP is made of nn.Linear layers and the U-Net itself has none; the first
  nn.Linear called in forward receives the tile wind statistic.
- DualFrameUNet: one shared trunk module (the largest module whose input is a 14-channel 96x96 canvas) runs on
  both the north-up and the aligned canvas (two calls, or one call on the concatenated batch) and returns a
  spatial map; fusion is per-pixel (1x1 conv + gate).
"""
import numpy as np
import pytest
import torch
from torch import nn

from helpers import make_tiles

NEW = ['film_unet', 'dualframe_unet', 'dualnorth_unet', 'dualplacebo_unet', 'p4_unet', 'p4_unet_north']


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def build(name, seed=0):
    from src.models import build_model
    torch.manual_seed(seed)
    return build_model(name, 14, 0).eval()


def canvas(n=3, seed=0, **kw):
    """(n,14,96,96) float32 north-up canvas from synthetic raw tiles"""
    from src.data import Warp
    x, _ = make_tiles(n, seed=seed, **kw)
    z = Warp(canvas=96, device='cpu').inputs(torch.as_tensor(x.astype(np.float32)), torch.zeros(n),
                                              torch.zeros(n, dtype=torch.bool))
    return z.float(), x


def rot_canvas(z, k):
    """rotate the canvas by k quarter turns (torch.rot90 sense) and the (u, v) vector with it"""
    r = torch.rot90(z, k, dims=(-2, -1)).clone()
    u, v = r[:, 9].clone(), r[:, 10].clone()
    # torch.rot90(k=1) turns the image counter-clockwise: east (u) becomes north (v)
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
    r[:, 9], r[:, 10] = c * u - s * v, s * u + c * v
    return r


# ---- registry, shapes, budget --------------------------------------------------------------------

@pytest.mark.parametrize('name', NEW)
def test_build_forward_budget(name):
    m = build(name)
    z, _ = canvas(2)
    out = m(z)
    assert out.shape == (2, 1, 96, 96), out.shape
    assert torch.isfinite(out).all()
    n = sum(p.numel() for p in m.parameters())
    assert 1.5e6 <= n <= 3.5e6, (name, n)


def test_old_names_still_build():
    for name in ('small_unet', 'huot_ae'):
        assert build(name)(canvas(1)[0]).shape == (1, 1, 96, 96)


def test_rot_canvas_matches_warp():
    """sanity of this file's helper: a quarter turn of the theta=0 canvas equals Warp at theta = +k*90 deg"""
    from src.data import Warp
    z, x = canvas(2, seed=5)
    w = Warp(canvas=96, device='cpu')
    for k in (1, 2, 3):
        theta = torch.full((2,), k * np.pi / 2)
        ref = w.inputs(torch.as_tensor(x.astype(np.float32)), theta, torch.zeros(2, dtype=torch.bool))
        assert (rot_canvas(z, k) - ref).abs().max() < 1e-4, k


# ---- FiLM (E-1) ----------------------------------------------------------------------------------

def _linear_trace(model, z, replace=None):
    """run model; return (output, input of the first nn.Linear call). replace: tensor substituted for that input"""
    seen = []

    def pre(mod, args):
        if seen:
            return None
        seen.append(args[0].detach().clone())
        return (replace.to(args[0]),) if replace is not None else None
    hooks = [m.register_forward_pre_hook(pre) for m in model.modules() if isinstance(m, nn.Linear)]
    try:
        out = model(z)
    finally:
        for h in hooks:
            h.remove()
    assert seen, 'FilmUNet: no nn.Linear wind-embedding call found'
    return out, seen[0]


def test_film_wind_statistic_from_masked_wind_channels():
    m = build('film_unet')
    z, _ = canvas(3, seed=1)
    _, stat = _linear_trace(m, z)
    other = z.clone()
    other[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]] += torch.randn_like(other[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]])
    outside = z.clone()
    pad = z[:, 12:13] == 0
    outside[:, 9:11] = torch.where(pad, torch.full_like(z[:, 9:11], 5.0), z[:, 9:11])
    for zz, what in ((other, 'non-wind channels'), (outside, 'wind outside validity')):
        assert torch.allclose(_linear_trace(m, zz)[1], stat, atol=1e-5), f'wind embedding input depends on {what}'
    windier = z.clone()
    windier[:, 9] += 0.5 * z[:, 12]
    assert not torch.allclose(_linear_trace(m, windier)[1], stat, atol=1e-4), 'embedding ignores the wind'


def test_film_identity_at_init_and_live_after():
    m = build('film_unet')
    z, _ = canvas(3, seed=2)
    base, stat = _linear_trace(m, z)
    fake = torch.randn_like(stat) * 3
    out, _ = _linear_trace(m, z, replace=fake)
    assert torch.allclose(out, base, atol=1e-5), 'FiLM is not the identity at init (gamma=1, beta=0)'
    torch.manual_seed(0)
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            mod.weight.normal_(0, 0.5)
            mod.bias is not None and mod.bias.normal_(0, 0.5)
    live, _ = _linear_trace(m, z)
    moved, _ = _linear_trace(m, z, replace=fake)
    assert (live - moved).abs().max() > 1e-3, 'decoder output does not respond to the wind embedding'


# ---- dual frame (F-1) ----------------------------------------------------------------------------

def _pair(seed=0):
    w = build('dualframe_unet', seed)
    n = build('dualnorth_unet', seed)
    n.load_state_dict(w.state_dict())          # capacity control: identical parameter set
    return w, n


def test_dual_capacity_identical():
    w, n = _pair()
    assert sum(p.numel() for p in w.parameters()) == sum(p.numel() for p in n.parameters())


@pytest.mark.parametrize('th,vs', [(180, 4.0), (0, 0.0)])
def test_dual_wind_equals_north_when_wind_up_or_calm(th, vs):
    """wind already pointing up (TO = north) or calm tile (angle 0): the aligned copy is the north-up copy,
    so the two modes with the same weights give the same output"""
    w, n = _pair()
    z, _ = canvas(2, seed=3, th=th, vs=vs, vs_noise=0)
    assert (w(z) - n(z)).abs().max() < 1e-3


def _trunk_calls(model, z, edit=None):
    """find the shared trunk and its north / aligned inputs; edit(aligned_output) may replace the aligned output"""
    calls = []

    def hook(mod, args, out, name=None):
        calls.append((name, args[0].detach().clone(), out))
    hooks = [m.register_forward_hook(lambda mod, a, o, name=nm: hook(mod, a, o, name))
             for nm, m in model.named_modules() if nm]
    try:
        model(z)
    finally:
        for h in hooks:
            h.remove()
    size = {nm: sum(p.numel() for p in m.parameters()) for nm, m in model.named_modules()}
    cand = [c for c in calls if c[1].dim() == 4 and c[1].shape[1:] == (14, 96, 96)]
    assert cand, 'no module takes the 14-channel canvas'
    trunk = max({c[0] for c in cand}, key=lambda k: size[k])
    ins = [c[1] for c in cand if c[0] == trunk]
    ins = torch.cat(ins) if len(ins) > 1 else ins[0]
    assert ins.shape[0] == 2 * z.shape[0], f'trunk {trunk} must see north + aligned canvases, got {ins.shape}'
    return trunk, ins[:z.shape[0]], ins[z.shape[0]:]


def test_dual_aligned_copy_points_wind_up():
    """east wind: the in-model aligned canvas equals Warp at theta = 90 deg (wind up, u/v rotated analytically)"""
    from src.data import Warp
    w, _ = _pair()
    z, x = canvas(2, seed=4, th=270, vs=4.0, vs_noise=0)
    _, a, b = _trunk_calls(w, z)
    north, aligned = (a, b) if (a - z).abs().max() < 1e-5 else (b, a)
    assert (north - z).abs().max() < 1e-5, 'one trunk input must be the untouched north-up canvas'
    ref = Warp(canvas=96, device='cpu').inputs(torch.as_tensor(x.astype(np.float32)), torch.full((2,), np.pi / 2),
                                               torch.zeros(2, dtype=torch.bool))
    inner = torch.nn.functional.max_pool2d(1 - ref[:, 12:13], 3, 1, 1)[:, 0] == 0    # eroded valid region
    err = (aligned - ref).abs()
    assert err[:, :11].permute(1, 0, 2, 3)[:, inner].max() < 1e-3, 'aligned canvas differs from Warp(theta=90)'
    assert aligned[:, 10][inner].mean() > 0.9 and aligned[:, 9][inner].abs().max() < 1e-3   # v = +4/4, u = 0
    assert (err[:, 11:13] < 1e-3).float().mean() > 0.99


def test_dual_aligned_stream_inverse_rotated_before_fusion():
    """a spike placed in the aligned-stream trunk output reaches the output at the inverse-rotated pixel"""
    from src.data import Warp
    w, _ = _pair()
    z, x = canvas(1, seed=6, th=270, vs=4.0, vs_noise=0)
    trunk, a, b = _trunk_calls(w, z)
    aligned_second = (a - z).abs().max() < 1e-5
    # quarter turn that Warp uses for theta = 90 deg on this canvas
    ref = Warp(canvas=96, device='cpu').inputs(torch.as_tensor(x.astype(np.float32)), torch.full((1,), np.pi / 2),
                                               torch.zeros(1, dtype=torch.bool))
    k = [kk for kk in (1, 3) if (torch.rot90(z[:, :9], kk, dims=(-2, -1)) - ref[:, :9]).abs().max() < 1e-3]
    assert k, 'could not relate Warp theta=90 to a quarter turn'
    spike = torch.zeros(1, 1, 96, 96)
    spike[0, 0, 30, 60] = 1.
    q = np.unravel_index(int(torch.rot90(spike, -k[0], dims=(-2, -1)).argmax()), (96, 96))
    mod = dict(w.named_modules())[trunk]
    outs = []
    for amp in (0., 10.):
        def hook(m, args, out):
            out = out.clone()
            half = slice(out.shape[0] // 2, None) if aligned_second else slice(0, out.shape[0] // 2)
            if out.shape[0] == 1:          # two separate calls: edit only the aligned one
                if (args[0] - z).abs().max() < 1e-5:
                    return out
                half = slice(None)
            out[half] = amp * spike.expand_as(out[half])
            return out
        h = mod.register_forward_hook(hook)
        try:
            outs.append(w(z))
        finally:
            h.remove()
    d = (outs[1] - outs[0]).abs()[0, 0]
    p = np.unravel_index(int(d.argmax()), d.shape)
    assert d.max() > 1e-6 and abs(p[0] - q[0]) <= 1 and abs(p[1] - q[1]) <= 1, (p, q)


# ---- p4 (G-1) ------------------------------------------------------------------------------------

def _rel(a, b):
    return float((a - b).abs().max() / (1 + b.abs().max()))


@pytest.mark.parametrize('k', [1, 2, 3])
def test_p4_exact_rot90_equivariance(k):
    m = build('p4_unet')
    z, _ = canvas(2, seed=7)
    assert _rel(m(rot_canvas(z, k)), torch.rot90(m(z), k, dims=(-2, -1))) < 1e-4


def test_p4_ignores_wind_direction():
    """north=False uses speed only: turning every wind vector in place leaves the output unchanged"""
    m = build('p4_unet')
    z, _ = canvas(2, seed=8)
    t = z.clone()
    a = 1.1
    t[:, 9], t[:, 10] = np.cos(a) * z[:, 9] - np.sin(a) * z[:, 10], np.sin(a) * z[:, 9] + np.cos(a) * z[:, 10]
    assert _rel(m(t), m(z)) < 1e-4


def test_p4_north_breaks_equivariance():
    m = build('p4_unet_north')
    z, _ = canvas(2, seed=9)
    assert _rel(m(rot_canvas(z, 1)), torch.rot90(m(z), 1, dims=(-2, -1))) > 1e-3


# ---- wind_shuffle (D-6) -------------------------------------------------------------------------

class _Recorder(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, z):
        self.seen.append(z.detach().clone())
        return torch.zeros(len(z), 1, z.shape[-2], z.shape[-1])


def test_wind_shuffle_at_eval():
    """R5s: predict feeds the model channels 9-10 permuted across the tiles of the batch (other channels
    untouched), the same permutation on every call"""
    from src.data import Warp
    from src.evaluate import predict
    from src.train import load_config
    from helpers import ROOT
    config = load_config(ROOT / 'configs' / 'R5s.yaml')
    assert config.get('wind_shuffle') is True and config['angle_mode'] == 'none'
    x, _ = make_tiles(16, seed=10, vs_noise=0.5, th_noise=20)
    ref = Warp(canvas=96, device='cpu').inputs(torch.as_tensor(x.astype(np.float32)), torch.zeros(16),
                                               torch.zeros(16, dtype=torch.bool))
    zs = []
    for _ in range(2):
        rec = _Recorder()
        predict(rec, x, config, 'cpu')
        zs.append(torch.cat(rec.seen))
    assert torch.equal(zs[0], zs[1]), 'eval shuffle is not deterministic'
    z = zs[0]
    keep = [c for c in range(14) if c not in (9, 10)]
    assert (z[:, keep] - ref[:, keep]).abs().max() < 1e-5, 'shuffle touched non-wind channels'
    src = []
    for i in range(16):
        d = [(z[i, 9:11] - ref[j, 9:11]).abs().max() for j in range(16)]
        assert min(d) < 1e-5, f'tile {i}: wind field is not another tile\'s wind'
        src.append(int(np.argmin(d)))
    assert sorted(src) == list(range(16)), 'not a permutation'
    assert sum(s != i for i, s in enumerate(src)) >= 8, f'permutation barely moves tiles: {src}'
    plain = dict(config, wind_shuffle=False)
    rec = _Recorder()
    predict(rec, x, plain, 'cpu')
    assert (torch.cat(rec.seen) - ref).abs().max() < 1e-5


# ---- dual placebo controls ---------------------------------------------------------------------
# The second-stream angle is a hash of the VISIBLE elevation (canvas ch 0, centre 64x64, 1 m), so it is
# checked by properties, not by equality with src.data.placebo_angle. the angle is read black-box from the
# second trunk input: the aligned copy rotates (u, v) analytically with the frame, so
# theta = TO(north canvas) - TO(second canvas), both validity-masked means.

class _Stop(Exception):
    pass


def _second_inputs(model, z, trunk):
    """second-stream trunk input for a batch, without running the trunk (pre-hook aborts the forward)"""
    got = []
    mod = dict(model.named_modules())[trunk]

    def pre(m, args):
        got.append(args[0].detach().clone())
        if sum(len(g) for g in got) >= 2 * len(z):
            raise _Stop
    h = mod.register_forward_pre_hook(pre)
    try:
        model(z)
    except _Stop:
        pass
    finally:
        h.remove()
    ins = torch.cat(got)
    a, b = ins[:len(z)], ins[len(z):]
    return b if (a - z).abs().max() < 1e-5 else a


def _to_angle(c):
    v = c[:, 12]
    n = v.sum((1, 2)).clamp_min(1)
    return torch.atan2((c[:, 9] * v).sum((1, 2)) / n, (c[:, 10] * v).sum((1, 2)) / n).double().numpy()


@pytest.fixture(scope='module')
def placebo_model():
    m = build('dualplacebo_unet')
    trunk, _, _ = _trunk_calls(m, canvas(1, seed=13)[0])
    return m, trunk


def test_dual_placebo_capacity_equals_r12():
    w, p = build('dualframe_unet'), build('dualplacebo_unet')
    assert [(k, v.shape) for k, v in w.state_dict().items()] == [(k, v.shape) for k, v in p.state_dict().items()]


def test_dual_placebo_deterministic_wind_free(placebo_model):
    """same canvas -> same second stream; turning every wind vector 90 deg leaves its geometry unchanged; two
    tiles with the same visible elevation (other channels and wind differ) get the same angle"""
    m, trunk = placebo_model
    z, _ = canvas(4, seed=14, vs_noise=0.5)
    s1, s2 = _second_inputs(m, z, trunk), _second_inputs(m, z, trunk)
    assert torch.equal(s1, s2), 'not deterministic'
    t = z.clone()
    t[:, 9], t[:, 10] = -z[:, 10], z[:, 9]
    st = _second_inputs(m, t, trunk)
    assert (st[:, [0, 12]] - s1[:, [0, 12]]).abs().max() < 1e-5, 'placebo angle depends on the wind'
    q = z.clone()
    q[1, 0] = q[0, 0]                      # same visible elevation, everything else from another tile
    sq = _second_inputs(m, q, trunk)
    a0, a1 = _to_angle(q[:2]) - _to_angle(sq[:2])
    assert abs(np.angle(np.exp(1j * (a0 - a1)))) < np.deg2rad(2), ('same elevation, different angle', a0, a1)
    assert (sq[1, 0] - sq[0, 0]).abs().max() < 1e-4


def _circ_corr(a, b):
    """Jammalamadaka-SenGupta circular correlation"""
    a0 = np.angle(np.exp(1j * a).mean())
    b0 = np.angle(np.exp(1j * b).mean())
    sa, sb = np.sin(a - a0), np.sin(b - b0)
    return float((sa * sb).sum() / np.sqrt((sa ** 2).sum() * (sb ** 2).sum()))


def test_dual_placebo_angles_uniform_and_wind_free(placebo_model, val_xy):
    """real val tiles: angles spread over [0, 2pi) (Rayleigh p > 1e-3, every quadrant 15-35%), distinct, and
    uncorrelated with the wind angle (|circular corr| < 0.1)"""
    from src.data import Warp, wind_to_angle
    m, trunk = placebo_model
    x = val_xy[0]
    idx = np.random.default_rng(0).choice(len(x), 1000, replace=False)
    w = Warp(canvas=96, device='cpu')
    theta, wind = [], np.asarray(wind_to_angle(x[idx]), np.float64)
    distinct = len({x[i, 0].tobytes() for i in idx})          # val holds exact duplicate rasters (A3)
    for k in range(0, len(idx), 100):
        xb = torch.as_tensor(x[idx[k:k + 100]].astype(np.float32))
        z = w.inputs(xb, torch.zeros(len(xb)), torch.zeros(len(xb), dtype=torch.bool)).float()
        theta.append(_to_angle(z) - _to_angle(_second_inputs(m, z, trunk)))
    theta = np.mod(np.concatenate(theta), 2 * np.pi)
    n = len(theta)
    r = np.abs(np.exp(1j * theta).mean())
    assert np.exp(-n * r * r) > 1e-3, f'placebo angles not uniform: mean resultant {r:.3f}'
    q = np.bincount((theta // (np.pi / 2)).astype(int) % 4, minlength=4) / n
    assert q.min() > 0.15 and q.max() < 0.35, q
    # 0.05 deg bins: ~94% of distinct rasters land in their own bin by chance; a collapsed hash would not
    assert len(np.unique(np.round(np.degrees(theta) / 0.05))) > 0.8 * distinct, 'angles collapse to few values'
    c = _circ_corr(theta, wind)
    assert abs(c) < 0.1, f'placebo angle correlates with wind angle: {c:.3f}'
