"""Converted NPZ files, published constants and device utilities."""
import zipfile

import numpy as np
import pytest

from helpers import CH, FEATURES, N_SPLIT, ROOT

RAW = ROOT / 'data' / 'raw_hf' / 'data'


def npz_header(path, key):
    """(shape, dtype) of one npz member without decompressing the array"""
    with zipfile.ZipFile(path) as z, z.open(f'{key}.npy') as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read(f)
    return shape, dtype


# ---- no data needed -------------------------------------------------------------------------

def test_constants():
    from src.constants import DATA_STATS, INPUT_FEATURES
    assert tuple(INPUT_FEATURES) == FEATURES
    for name in FEATURES + ('FireMask',):
        assert name in DATA_STATS, name
        lo, hi, mean, std = DATA_STATS[name][:4]
        assert lo < hi and std > 0, name
    # Official wind-direction and wind-speed statistics.
    lo, hi, mean, std = DATA_STATS['th']
    assert (lo, hi) == (0., 360.) and abs(mean - 190.3) < 0.1 and abs(std - 72.6) < 0.1
    lo, hi, mean, std = DATA_STATS['vs']
    assert lo == 0. and abs(hi - 10.) < 0.05 and abs(mean - 3.9) < 0.06 and abs(std - 1.4) < 0.02
    assert tuple(DATA_STATS['PrevFireMask'][:4]) == (-1., 1., 0., 1.)


def test_utils(monkeypatch):
    import torch
    from src.utils import get_device, git_sha, set_seed
    monkeypatch.delenv('NDWS_DEVICE', raising=False)
    want = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    assert torch.device(get_device()).type == want
    monkeypatch.setenv('NDWS_DEVICE', 'cpu')            # override
    assert torch.device(get_device()).type == 'cpu'
    set_seed(123)
    a = (torch.rand(5), np.random.rand(5))
    set_seed(123)
    b = (torch.rand(5), np.random.rand(5))
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert isinstance(git_sha(), str) and git_sha()


# ---- real data -------------------------------------------------------------------------------

def test_counts_shapes_dtypes(real_data):
    for split, n in N_SPLIT.items():
        with zipfile.ZipFile(real_data[split]) as z:
            keys = {m.removesuffix('.npy') for m in z.namelist()}
        assert {'x', 'y'} <= keys, (split, keys)
        shape, dtype = npz_header(real_data[split], 'x')
        assert shape == (n, 12, 64, 64) and dtype == np.float16, (split, shape, dtype)
        shape, dtype = npz_header(real_data[split], 'y')
        assert shape == (n, 64, 64) and dtype == np.int8, (split, shape, dtype)


def test_label_values(real_data):
    # value-set integrity only; no metric is computed on any label here
    for split in N_SPLIT:
        with np.load(real_data[split]) as d:
            y = d['y']
        assert set(np.unique(y).tolist()) <= {-1, 0, 1}, split
        if split == 'train':
            # Released next-day masks contain about 0.98% fire and 1.77% uncertain pixels.
            fire, unk = (y == 1).mean(), (y == -1).mean()
            assert 0.005 < fire < 0.02 and 0.005 < unk < 0.04, (fire, unk)


@pytest.mark.parametrize('split', ['val', 'test'])
def test_input_ranges_and_order(real_data, split):
    with np.load(real_data[split]) as d:
        x = d['x']
    c = lambda name: x[:, CH[name]].astype(np.float32)  # noqa: E731
    assert np.isfinite(x).all()
    assert set(np.unique(x[:, CH['PrevFireMask']]).tolist()) <= {-1., 0., 1.}
    th, vs = c('th'), c('vs')
    assert th.min() >= 0 and th.max() <= 360, (th.min(), th.max())
    assert vs.min() >= 0 and vs.max() <= 20, (vs.min(), vs.max())
    assert 2.5 < vs.mean() < 5.5
    assert 120 < th.mean() < 260
    assert 200 < c('elevation').mean() < 1500
    assert 1000 < c('NDVI').mean() < 9000
    assert 0 < c('sph').mean() < 0.05
    assert c('pr').min() >= 0 and c('erc').min() >= 0 and c('population').min() >= 0
    tmmn, tmmx = c('tmmn').mean(), c('tmmx').mean()
    assert 240 < tmmn < tmmx < 330, (tmmn, tmmx)


def test_matches_raw_zarr(real_data):
    """channel order and labels equal the HF mirror variables by name (val split, 40 tiles).
    the mirror holds interpolation garbage (th down to -18161, vs < 0, population 27103); converted values
    may be cleaned/clipped there, so values are compared where raw lies inside the DATA_STATS clip range
    and the wind is physical (0 <= th <= 360, vs >= 0)."""
    if not (RAW / 'eval.zarr.zip').exists():
        pytest.skip('raw HF zarr absent')
    import xarray as xr
    from zarr.storage import ZipStore

    from src.constants import DATA_STATS
    with np.load(real_data['val']) as d:
        x, y = d['x'], d['y']
    idx = np.sort(np.random.default_rng(0).choice(N_SPLIT['val'], 40, replace=False))
    with ZipStore(RAW / 'eval.zarr.zip', mode='r') as store:
        ds = xr.open_zarr(store, group='eval.zarr', chunks=None, mask_and_scale=False, consolidated=False)
        # D-015: the HF mirror stores row 0 = south; converted tensors are north-up
        get = lambda n: ds[n].isel(time=idx).transpose('time', 'y', 'x').values[:, ::-1]  # noqa: E731
        th, vs = get('th'), get('vs')
        wind_ok = (th >= 0) & (th <= 360) & (vs >= 0)
        for name in FEATURES:
            raw = get(name)
            lo, hi = DATA_STATS[name][:2]
            ok = (raw >= lo) & (raw <= hi) & (wind_ok if name in ('th', 'vs') else True)
            assert ok.mean() > 0.5, (name, ok.mean())
            np.testing.assert_array_equal(x[idx, CH[name]][ok], raw[ok].astype(np.float16), err_msg=name)
        np.testing.assert_array_equal(y[idx], get('FireMask').astype(np.int8))


# ---- frame orientation (D-015): row 0 must be north ----------------------------------------------
# thresholds: before the D-015 flip the HF tensors gave aspect corr -0.045 (27.7% of tiles > 0), tmmx
# residual -0.023 K/px (34.5% > 0) and A1 N-S Spearman -0.041 (p=2e-5); a north-up frame flips all signs.

def _tile_corr(a, b):
    a = a - a.mean((1, 2), keepdims=True)
    b = b - b.mean((1, 2), keepdims=True)
    return (a * b).sum((1, 2)) / np.sqrt((a * a).sum((1, 2)) * (b * b).sum((1, 2)) + 1e-12)


def test_frame_north_up_physics(real_data, val_xy):
    """north-facing slopes are greener and the south is warmer (northern hemisphere): with row 0 = north,
    NDVI correlates positively with d(elevation)/d(row) and the elevation-adjusted tmmx rises with row"""
    x = val_xy[0].astype(np.float32)
    el, ndvi, tmx = x[:, CH['elevation']], x[:, CH['NDVI']], x[:, CH['tmmx']]
    ok = (el.std((1, 2)) > 20) & (ndvi.std((1, 2)) > 50)
    assert ok.sum() > 500
    c = _tile_corr(ndvi, np.gradient(el, axis=1))[ok]
    assert c.mean() > 0.02 and (c > 0).mean() > 0.6, ('aspect test says row 0 is not north', c.mean(), (c > 0).mean())
    rows = np.repeat(np.arange(64), 64).astype(np.float64)
    cols = np.tile(np.arange(64), 64).astype(np.float64)
    slope = []
    for i in np.flatnonzero(ok)[:800]:
        a = np.c_[np.ones(4096), rows, cols, el[i].ravel()]
        slope.append(np.linalg.lstsq(a, tmx[i].ravel(), rcond=None)[0][1])
    slope = np.array(slope)
    assert slope.mean() > 0 and (slope > 0).mean() > 0.55, (
        'tmmx test says row 0 is not north',
        slope.mean(),
        (slope > 0).mean(),
    )


def test_frame_growth_follows_wind_north_south(real_data):
    """A1 by component on train: north growth (-d row) is positively rank-correlated with the north wind
    component (TO vector), i.e. the N-S axis of the raster agrees with th"""
    from scipy.stats import spearmanr
    with np.load(real_data['train']) as d:
        x, y = d['x'], d['y']
    prev = x[:, CH['PrevFireMask']]
    th = np.deg2rad(x[:, CH['th']].astype(np.float64) + 180)
    vs = x[:, CH['vs']].astype(np.float64)
    wv = (vs * np.cos(th)).sum((1, 2))
    gy, keep = np.zeros(len(x)), np.zeros(len(x), bool)
    for i in range(len(x)):
        old = np.argwhere(prev[i] == 1)
        new = np.argwhere((y[i] == 1) & (prev[i] == 0))
        if len(old) and len(new) >= 5:
            dr, dc = new.mean(0) - old.mean(0)
            gy[i], keep[i] = -dr, np.hypot(dr, dc) >= 1
    r = spearmanr(gy[keep], wv[keep])
    assert r.statistic > 0 and r.pvalue < 0.01, (r.statistic, r.pvalue, int(keep.sum()))
