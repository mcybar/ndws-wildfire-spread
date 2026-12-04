"""Wind conventions, angle schedules and the Warp operator.

frame conventions used here: row 0 = north, columns increase eastward, bearings clockwise from north.
"""
import numpy as np
import pytest
import torch

from helpers import CH, TWO_PI, angdiff, bearing_offset, centroid_bearing, disk, make_tiles, normalize_ref

C0 = 16                      # the 64 tile sits at canvas[16:80, 16:80] for theta = 0
CANVAS_CENTER = (47.5, 47.5)
INSIDE = np.zeros((96, 96), bool)
INSIDE[C0:C0 + 64, C0:C0 + 64] = True


def warp():
    from src.data import Warp
    return Warp(canvas=96, device='cpu')


def _t(a):
    return torch.as_tensor(np.ascontiguousarray(a, np.float32))


def _f(flip, n):
    return torch.as_tensor(np.broadcast_to(np.asarray(flip, bool), (n,)).copy())


def run_inputs(x, theta, flip=False):
    n = len(x)
    out = warp().inputs(_t(x.astype(np.float32)), _t(np.broadcast_to(theta, (n,))), _f(flip, n))
    return out.detach().cpu().double().numpy()


def run_labels(y, theta, flip=False):
    n = len(y)
    return warp().labels(torch.as_tensor(y), _t(np.broadcast_to(theta, (n,))), _f(flip, n)).cpu()


def run_unwarp(p, theta, flip=False):
    n = len(p)
    p = torch.as_tensor(p, dtype=torch.float32)
    return warp().unwarp(p, _t(np.broadcast_to(theta, (n,))), _f(flip, n)).detach().cpu().double().numpy()


def sched(mode, x, train, seed=0, **kw):
    from src.data import angle_schedule
    return np.asarray(angle_schedule(mode, x, np.random.default_rng(seed), train=train, **kw), np.float64)


def fire_tiles(n, seed):
    """labels with 1-2 compact fire blobs away from the tile border"""
    rng = np.random.default_rng(seed)
    y = np.zeros((n, 64, 64), np.int8)
    for i in range(n):
        for _ in range(rng.integers(1, 3)):
            y[i][disk(rng.uniform(20, 44, 2), rng.uniform(4, 9))] = 1
    return y


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


# ---- conventions -------------------------------------------------------------------------------

def test_wind_to_angle_from_to_convention():
    """th is wind FROM; tile angle is the TO direction (th + 180), clockwise from north"""
    from src.data import wind_to_angle
    x, _ = make_tiles(4, th=[270, 0, 90, 180], vs=3, vs_noise=0)
    a = np.asarray(wind_to_angle(x), np.float64)
    assert a.shape == (4,)
    assert angdiff(a, np.deg2rad([90, 180, 270, 0])).max() < 1e-3, np.rad2deg(a)
    # raw frame, theta = 0: wind from the west blows east -> u = +vs/4, v = 0
    ctr = run_inputs(x[:1], 0.)[0][:, INSIDE]      # (14, 4096)
    np.testing.assert_allclose(ctr[9], 0.75, atol=1e-3)
    np.testing.assert_allclose(ctr[10], 0., atol=1e-3)
    # wind from the north blows south -> v = -vs/4
    ctr = run_inputs(x[1:2], 0.)[0][:, INSIDE]
    np.testing.assert_allclose(ctr[10], -0.75, atol=1e-3)


def test_wind_to_angle_circular_speed_weighted():
    from src.data import tile_speed, wind_to_angle
    x, _ = make_tiles(2, vs_noise=0)
    th, vs = x[:, CH['th']], x[:, CH['vs']]
    th[0, :, :32], th[0, :, 32:], vs[0] = 350, 10, 2      # circular: from north -> TO = 180 (naive mean says 0)
    th[1, :, :32], vs[1, :, :32] = 0, 1                   # TO south, weight 1
    th[1, :, 32:], vs[1, :, 32:] = 90, 3                  # TO west, weight 3
    a = np.asarray(wind_to_angle(x), np.float64)
    want1 = np.arctan2(-1.5, -0.5) % TWO_PI              # 251.6 deg; unweighted would be 225
    assert angdiff(a, [np.pi, want1]).max() < np.deg2rad(0.5), np.rad2deg(a)
    np.testing.assert_allclose(np.asarray(tile_speed(x), np.float64), [2., 2.], atol=1e-3)


# ---- Warp identity at theta = 0 ------------------------------------------------------------------

# Identity tolerance is 1e-6. Masks are checked exactly; continuous channels use 2e-5
# because float32 z-scores of raw temperatures cannot reach 1e-6 (tmmx ~300 K, mean 295.2 is not
# representable: ~1e-6 error before any warp) and float32 affine_grid adds ~3e-6 px of sampling jitter.
# any real misregistration (half-pixel shift, align_corners mismatch) is >= 1e-2 on these fields.
ATOL_ID = 2e-5


def test_identity_inputs():
    from src.constants import DATA_STATS
    x, _ = make_tiles(6, seed=1)
    x[0, CH['elevation'], 28:33, 28:33] = 4000.     # beyond max_clip: must be clipped before z-scoring
    x[1, CH['population'], 5:8, 40:43] = 3000.
    out = run_inputs(x, 0.)
    assert out.shape == (6, 14, 96, 96)
    ctr = out[:, :, C0:C0 + 64, C0:C0 + 64]
    np.testing.assert_allclose(ctr[:, :9], normalize_ref(x, DATA_STATS), rtol=1e-5, atol=ATOL_ID)
    to = np.deg2rad(x[:, CH['th']].astype(np.float64) + 180)
    vs = x[:, CH['vs']].astype(np.float64)
    np.testing.assert_allclose(ctr[:, 9], vs * np.sin(to) / 4, atol=ATOL_ID)
    np.testing.assert_allclose(ctr[:, 10], vs * np.cos(to) / 4, atol=ATOL_ID)
    np.testing.assert_array_equal(ctr[:, 11], x[:, CH['PrevFireMask']])
    assert (ctr[:, 12] == 1).all() and (ctr[:, 13] == 0).all()
    assert (out[:, :, ~INSIDE] == 0).all()   # pads: continuous 0, u/v 0, prev 0, validity 0


def test_identity_labels_and_unwarp():
    _, y = make_tiles(4, seed=2)
    lab = run_labels(y, 0.)
    assert lab.shape == (4, 96, 96) and lab.dtype == torch.int8
    lab = lab.numpy()
    np.testing.assert_array_equal(lab[:, INSIDE].reshape(4, 64, 64), y)
    assert (lab[:, ~INSIDE] == -1).all()
    from scipy.ndimage import zoom
    p = zoom(np.random.default_rng(0).uniform(0, 1, (4, 12, 12)), (1, 8, 8), order=1)
    back = run_unwarp(p, 0.)
    assert back.shape == (4, 64, 64)
    np.testing.assert_allclose(back, p[:, C0:C0 + 64, C0:C0 + 64], atol=1e-5)


# ---- masks stay categorical -------------------------------------------------------------------------

def test_masks_nearest():
    x, y = make_tiles(16, seed=3)
    x[:, CH['PrevFireMask']] = y          # includes -1 pixels
    rng = np.random.default_rng(3)
    theta, flip = rng.uniform(0, TWO_PI, 16), rng.random(16) < 0.5
    lab = run_labels(y, theta, flip)
    assert lab.dtype == torch.int8
    lab = lab.numpy()
    assert set(np.unique(lab).tolist()) <= {-1, 0, 1}
    assert (lab[:, [0, 0, -1, -1], [0, -1, 0, -1]] == -1).all()       # corners are padding
    out = run_inputs(x, theta, flip)
    assert set(np.unique(out[:, 11]).tolist()) <= {-1., 0., 1.}
    assert set(np.unique(out[:, 12]).tolist()) <= {0., 1.}
    # labels and the input mask channel live in the same frame
    valid = out[:, 12] == 1
    assert (lab[valid] != out[:, 11][valid]).mean() < 1e-3
    assert (lab[~valid] == -1).all()


# ---- round trips (A2) -----------------------------------------------------------------------------

def test_roundtrip_iou_random_angles():
    n = 32
    y = fire_tiles(n, seed=4)
    rng = np.random.default_rng(4)
    theta, flip = rng.uniform(0, TWO_PI, n), rng.random(n) < 0.5
    fire = y == 1
    lab = run_labels(y, theta, flip)
    back = run_unwarp((lab == 1).float(), theta, flip) > 0.5
    assert iou(back, fire) > 0.9, iou(back, fire)
    x, _ = make_tiles(n, prev=y, y=y, seed=4)
    back = run_unwarp((run_inputs(x, theta, flip)[:, 11] == 1).astype(np.float32), theta, flip) > 0.5
    assert iou(back, fire) > 0.9, iou(back, fire)


def test_roundtrip_exact_at_90():
    y = fire_tiles(8, seed=5)
    y[np.random.default_rng(5).uniform(size=y.shape) < 0.03] = -1
    for k in range(4):
        for flip in (False, True):
            theta = k * np.pi / 2
            lab = run_labels(y, theta, flip)
            back = run_unwarp((lab == 1).float(), theta, flip) > 0.5
            assert iou(back, y == 1) == 1.0, (k, flip)
            np.testing.assert_array_equal(np.rint(run_unwarp(lab.float(), theta, flip)), y)


# ---- vector wind rotates with the frame ------------------------------------------------------------

def _mean_uv(out):
    v = out[:, 12] > 0.5
    return (out[:, 9] * v).sum((1, 2)) / v.sum((1, 2)), (out[:, 10] * v).sum((1, 2)) / v.sum((1, 2))


@pytest.mark.parametrize('flip', [False, True])
def test_aligned_wind_points_up(flip):
    th = np.array([0, 45, 90, 135, 180, 225, 270, 315, 10, 200, 300, 123.4])
    vs = np.random.default_rng(6).uniform(1.5, 6, 12)
    x, _ = make_tiles(12, th=th, vs=vs, th_noise=5, seed=6)
    theta = sched('aligned', x, train=False)
    mu, mv = _mean_uv(run_inputs(x, theta, flip))
    speed = x[:, CH['vs']].astype(np.float64).mean((1, 2))
    ang = np.rad2deg(np.arctan2(mu, mv))
    assert np.abs(ang).max() < 3, ang                              # u ~ 0, v > 0 per tile
    assert ((mv > 0.85 * speed / 4) & (mv < 1.05 * speed / 4)).all(), mv / (speed / 4)
    assert abs(mu.mean()) < 0.01 * mv.mean()                       # batch-mean u ~ 0


@pytest.mark.parametrize('flip', [False, True])
def test_raster_rotates_with_wind(flip):
    """a fire blob placed downwind in the raw tile ends up 'up' after alignment, and in general the
    raster and the (u, v) vector rotate the same way (catches vector-vs-raster sign mismatches)"""
    n = 12
    rng = np.random.default_rng(7)
    th = rng.uniform(0, 360, n)
    to = np.deg2rad(th + 180)
    prev = np.zeros((n, 64, 64), np.int8)
    for i in range(n):
        prev[i][disk(bearing_offset(to[i], 14), 3)] = 1
    x, _ = make_tiles(n, th=th, vs=4, prev=prev, seed=7)
    for theta in (sched('aligned', x, train=False), rng.uniform(0, TWO_PI, n)):
        out = run_inputs(x, theta, flip)
        mu, mv = _mean_uv(out)
        wind_dir = np.arctan2(mu, mv) % TWO_PI
        blob_dir = np.array([centroid_bearing(out[i, 11] == 1, CANVAS_CENTER)[0] for i in range(n)])
        assert angdiff(blob_dir, wind_dir).max() < np.deg2rad(8), np.rad2deg(angdiff(blob_dir, wind_dir))
        want = -(to - theta) if flip else to - theta     # frame rotation; flip mirrors left-right after it
        assert angdiff(blob_dir, want).max() < np.deg2rad(8)
    aligned_blob = [centroid_bearing(o == 1, CANVAS_CENTER)[0]
                    for o in run_inputs(x, sched('aligned', x, train=False), flip)[:, 11]]
    assert angdiff(aligned_blob, 0).max() < np.deg2rad(8)


def test_flip_mirrors_and_negates_u():
    x, _ = make_tiles(6, seed=8)
    theta = np.random.default_rng(8).uniform(0, TWO_PI, 6)
    a, b = run_inputs(x, theta, False), run_inputs(x, theta, True)
    mirrored = a[..., ::-1].copy()
    mirrored[:, 9] *= -1
    np.testing.assert_allclose(b, mirrored, atol=1e-4)


# ---- placebo angle -----------------------------------------------------------------------------------

def test_placebo_angle():
    from src.data import placebo_angle
    n = 60
    x, _ = make_tiles(n, seed=9)
    a = np.asarray(placebo_angle(x), np.float64)
    assert a.shape == (n,) and (a >= 0).all() and (a < TWO_PI).all()
    np.testing.assert_array_equal(a, np.asarray(placebo_angle(x.copy()), np.float64))      # deterministic
    perm = np.random.default_rng(9).permutation(n)
    np.testing.assert_array_equal(np.asarray(placebo_angle(x[perm]), np.float64), a[perm])  # order-free
    other, _ = make_tiles(n, seed=99)
    other[:, CH['elevation']] = x[:, CH['elevation']]
    np.testing.assert_array_equal(np.asarray(placebo_angle(other), np.float64), a)      # elevation only
    shifted = x.copy()
    shifted[:, CH['elevation']] = np.roll(x[:, CH['elevation']], 1, axis=-1)
    assert angdiff(np.asarray(placebo_angle(shifted), np.float64), a).min() > 1e-3        # new raster, new angle
    assert len(np.unique(np.round(a, 6))) == n
    assert np.bincount((a // (np.pi / 2)).astype(int), minlength=4).min() >= 2           # spread over circle


# ---- angle schedules -----------------------------------------------------------------

def test_schedule_none_random_randrot90():
    n = 400
    x, _ = make_tiles(n, seed=10)
    for train in (True, False):
        assert (sched('none', x, train) == 0).all()
    r = sched('random', x, True, seed=1)
    assert r.shape == (n,) and (r >= 0).all() and (r < TWO_PI).all()
    q = np.bincount((r // (np.pi / 2)).astype(int), minlength=4)
    assert q.min() > 60, q
    np.testing.assert_array_equal(r, sched('random', x, True, seed=1))   # paired seeds reproducible
    assert not np.array_equal(r, sched('random', x, True, seed=2))
    assert (sched('random', x, False) == 0).all()
    k = sched('randrot90', x, True, seed=1) / (np.pi / 2)
    assert np.abs(k - np.rint(k)).max() < 1e-6
    assert np.bincount(np.rint(k).astype(int) % 4, minlength=4).min() > 60
    assert (sched('randrot90', x, False) == 0).all()


def test_schedule_aligned_placebo():
    from src.data import placebo_angle, wind_to_angle
    x, _ = make_tiles(20, th_noise=10, seed=11)
    for train in (True, False):
        assert angdiff(sched('aligned', x, train), np.asarray(wind_to_angle(x))).max() < 1e-6
        assert angdiff(sched('placebo', x, train), np.asarray(placebo_angle(x))).max() < 1e-6


def test_schedule_snap():
    to = np.array([10, 50, 100, 200, 314])
    x, _ = make_tiles(5, th=(to + 180) % 360, vs_noise=0, seed=12)
    for train in (True, False):
        for mode in ('snap90', 'aligned90'):
            assert angdiff(sched(mode, x, train), np.deg2rad([0, 90, 90, 180, 270])).max() < 1e-5, mode
        assert angdiff(sched('snap45', x, train), np.deg2rad([0, 45, 90, 180, 315])).max() < 1e-5


def test_schedule_jitter():
    x, _ = make_tiles(200, seed=13)
    from src.data import wind_to_angle
    w = np.asarray(wind_to_angle(x), np.float64)
    j = sched('jitter', x, True, delta=15)
    d = angdiff(j, w)
    assert d.max() <= np.deg2rad(15) + 1e-6 and d.max() > np.deg2rad(10) and d.mean() > np.deg2rad(4)
    assert angdiff(sched('jitter', x, False, delta=15), w).max() < 1e-6


def test_schedule_tau():
    from src.data import wind_to_angle
    x, _ = make_tiles(4, th=[10, 100, 190, 280], vs=[0.5, 1.5, 2.5, 3.5], vs_noise=0, seed=14)
    w = np.asarray(wind_to_angle(x), np.float64)
    for train in (True, False):
        t = sched('tau', x, train, tau=2)
        assert angdiff(t, [0, 0, w[2], w[3]]).max() < 1e-6, t


# ---- loader --------------------------------------------------------------------------------------

def test_load_split_val(real_data, val_xy):
    from src.data import load_split
    x, y = load_split('val')
    assert x.dtype == np.float16 and x.shape == (1877, 12, 64, 64)
    assert y.dtype == np.int8 and y.shape == (1877, 64, 64)
    np.testing.assert_array_equal(x, val_xy[0])
    np.testing.assert_array_equal(y, val_xy[1])
