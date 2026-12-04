"""Metrics against sklearn and hand computations."""
import numpy as np
import pytest
from scipy.ndimage import distance_transform_cdt
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from helpers import TWO_PI, bearing_offset, disk


def M():
    import src.metrics
    return src.metrics


def sk_ap(p, y, mask=None):
    m = y != -1 if mask is None else mask & (y != -1)
    return average_precision_score(y[m] == 1, p[m])


def scores(n=60, prevalence=0.02, signal=1.5, seed=0, unk=0.02, y=None):
    """synthetic probability maps whose AP grows with `signal`; y = -1 sprinkled"""
    rng = np.random.default_rng(seed)
    if y is None:
        y = (rng.random((n, 64, 64)) < prevalence).astype(np.int8)
        y[rng.random(y.shape) < unk] = -1
    logit = signal * (y == 1) + rng.normal(size=y.shape) - 4
    return (1 / (1 + np.exp(-logit))).astype(np.float32), y


# ---- AP ------------------------------------------------------------------------------------------

def test_ap_pooled_is_sklearn_on_observed():
    p, y = scores(seed=1)
    assert abs(M().ap_pooled(p, y) - sk_ap(p, y)) < 1e-9
    q = p.copy()
    q[y == -1] = 1.0                           # unknown pixels must not matter
    assert abs(M().ap_pooled(q, y) - sk_ap(p, y)) < 1e-9


def test_ap_binary_predictor_not_trapezoid():
    """persistence-like binary scores: AP is the step estimator, not auc(recall, precision)"""
    rng = np.random.default_rng(2)
    y = (rng.random((40, 64, 64)) < 0.02).astype(np.int8)
    y[rng.random(y.shape) < 0.02] = -1
    p = np.where(y == 1, rng.random(y.shape) < 0.27, rng.random(y.shape) < 0.01).astype(np.float32)
    ref = sk_ap(p, y)
    pr, rc, _ = precision_recall_curve(y[y != -1] == 1, p[y != -1])
    assert auc(rc, pr) - ref > 0.1                      # the two estimators really differ here
    assert abs(M().ap_pooled(p, y) - ref) < 1e-9


def _hist(p, y, nbins=1024):
    m = M()
    edges = np.asarray(m.quantile_edges(p[y != -1], nbins=nbins))
    return np.asarray(m.tile_hist(p, y, edges)), edges


def binned_sk_ap(h):
    """sklearn AP on pseudo-scores = bin index: the exact AP of a summed histogram (ties = one bin)"""
    pos, neg = h.sum(0)
    b = np.arange(len(pos))
    s = np.r_[np.repeat(b, pos), np.repeat(b, neg)]
    return average_precision_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], s)


# random case (5% fire, AP ~0.33) and NDWS-like skew (1% fire, 1.77% unknown, AP ~0.35).
# plain uniform-quantile levels miss the 1e-3 target here by 3e-3 / 1.7e-2 because at 1% prevalence
# Most positives share the top bins; tail-dense levels achieve the required 1e-3 tolerance.
@pytest.mark.parametrize('prevalence,unk,signal', [(0.05, 0.02, 1.5), (0.01, 0.0177, 2.2)])
def test_hist_ap_matches_sklearn(prevalence, unk, signal):
    p, y = scores(n=60, prevalence=prevalence, unk=unk, signal=signal, seed=3)
    h, edges = _hist(p, y)
    assert np.all(np.diff(edges) >= 0)
    assert h.shape == (60, 2, 1024) and h.dtype == np.int32
    assert h.sum() == (y != -1).sum() and h[:, 0].sum() == (y == 1).sum()   # [pos, neg], y != -1 only
    np.testing.assert_array_equal(h[7].sum(-1), [(y[7] == 1).sum(), (y[7] == 0).sum()])
    assert abs(M().hist_ap(h) - binned_sk_ap(h)) < 1e-9          # AP arithmetic on the histogram is exact
    assert abs(M().hist_ap(h) - sk_ap(p, y)) < 1e-3, (M().hist_ap(h), sk_ap(p, y))   # binning is fine enough


def test_hist_ap_rank_consistent():
    _, y = scores(n=60, prevalence=0.01, seed=4)
    ref, got = [], []
    for k, signal in enumerate([0.5, 1.0, 1.5, 2.0, 2.5]):
        p, _ = scores(signal=signal, seed=10 + k, y=y)
        ref.append(sk_ap(p, y))
        got.append(M().hist_ap(_hist(p, y)[0]))
    assert np.all(np.diff(ref) > 0.005), ref
    assert list(np.argsort(got)) == list(np.argsort(ref)), (got, ref)


def test_ap_new_masks_annulus_and_counts_excluded():
    """only observed PrevFireMask=0 pixels within the 10-px dilation of PrevFireMask=1 are scored.
    pixels in the band where square / disk / diamond dilations disagree are set unknown so any
    reasonable 10-px dilation gives the same answer; everything outside is adversarial."""
    rng = np.random.default_rng(5)
    n = 6
    prev = np.zeros((n, 64, 64), np.float16)
    y = np.zeros((n, 64, 64), np.int8)
    p = np.zeros((n, 64, 64), np.float32)
    inside_all = np.zeros((n, 64, 64), bool)
    for i in range(n):
        if i in (2, 5):          # no previous fire: tile excluded and counted
            y[i] = rng.random((64, 64)) < 0.1
            p[i] = np.where(y[i] == 1, 0.01, 0.99)
            continue
        fire = disk(rng.uniform(26, 38, 2), rng.uniform(2, 5))
        prev[i][fire] = 1
        taxi = distance_transform_cdt(~fire, metric='taxicab')
        cheb = distance_transform_cdt(~fire, metric='chessboard')
        inside = (taxi <= 10) & ~fire
        outside = cheb > 10
        y[i][inside] = rng.random(inside.sum()) < 0.15
        p[i][inside] = np.clip(0.3 * y[i][inside] + rng.random(inside.sum()) * 0.7, 0, 1)
        y[i][~inside & ~outside & ~fire] = -1
        y[i][outside] = rng.random(outside.sum()) < 0.05
        p[i][outside] = np.where(y[i][outside] == 1, 0.001, 0.999)   # would wreck AP if included
        y[i][fire], p[i][fire] = 1, 1.0                                 # would inflate AP if included
        inside_all[i] = inside
    val, n_excl = M().ap_new(p, y, prev)
    assert int(n_excl) == 2
    assert abs(val - sk_ap(p, y, inside_all)) < 1e-9, (val, sk_ap(p, y, inside_all))


# ---- threshold metrics -----------------------------------------------------------------------------

def _one_tile(pairs, fill_p=0.99):
    p = np.full((1, 64, 64), fill_p, np.float32)
    y = np.full((1, 64, 64), -1, np.int8)           # everything else unknown -> ignored
    for k, (pv, yv) in enumerate(pairs):
        p[0, 0, k], y[0, 0, k] = pv, yv
    return p, y


def test_threshold_metrics_hand_case():
    p, y = _one_tile([(0.9, 1), (0.8, 1), (0.3, 1), (0.6, 0), (0.7, 0), (0.1, 0), (0.2, 0)])
    r = M().threshold_metrics(p, y, 0.5)
    # TP=2 FP=2 FN=1: P=1/2, R=2/3, F1=4/7, IoU=2/5, predicted/true area = 4/3
    want = dict(precision=0.5, recall=2 / 3, f1=4 / 7, iou=0.4, area_ratio=4 / 3)
    for k, v in want.items():
        assert abs(r[k] - v) < 1e-9, (k, r[k], v)


def test_f1_opt_threshold_maximizes_f1():
    p, y = scores(n=10, prevalence=0.03, signal=2.0, seed=6)
    s, t = p[y != -1].astype(np.float64), y[y != -1] == 1
    order = np.argsort(-s, kind='stable')
    tp = np.cumsum(t[order])
    k = np.arange(1, len(s) + 1)
    last = np.r_[s[order][1:] != s[order][:-1], True]       # cut only between distinct scores
    best = (2 * tp / (k + t.sum()))[last].max()
    thr = M().f1_opt_threshold(p, y)
    f1 = M().threshold_metrics(p, y, thr)['f1']
    assert f1 >= best - 1e-9, (f1, best)
    own = max(2 * (t & (s >= thr)).sum() / ((s >= thr).sum() + t.sum()),
              2 * (t & (s > thr)).sum() / ((s > thr).sum() + t.sum()))
    assert own >= best - 1e-9


# ---- direction-angle error ---------------------------------------------------------------------------

CENTER = (31.5, 31.5)


def dae_tile(grow, pred, new_r=3., dist=7.):
    """prev fire at the centre; new fire at `grow` bearing; top predictions at `pred` bearing, with a
    brighter decoy far outside the annulus on the opposite side and p=1 on the previous fire"""
    prev = disk(CENTER, 3)
    y = np.zeros((64, 64), np.int8)
    y[prev] = 1
    if grow is not None:
        y[disk(bearing_offset(grow, dist), new_r) & ~prev] = 1
    p = np.full((64, 64), 0.01, np.float32)
    p[disk(bearing_offset(pred, dist), new_r) & ~prev] = 0.9
    p[disk(bearing_offset(pred + np.pi, 26), 3.5)] = 1.0
    p[prev] = 1.0
    return p, y, prev.astype(np.float16)


def stack(tiles):
    return [np.stack(a) for a in zip(*tiles)]


def test_dae_summary():
    a = np.array([0., np.pi / 2, np.pi, np.nan, 0.2])
    r = M().dae_summary(a)
    assert r['n'] == 4 and abs(r['within45'] - 0.5) < 1e-9
    assert abs(r['median_deg'] - np.median(np.rad2deg([0, np.pi / 2, np.pi, 0.2]))) < 1e-6
    r = M().dae_summary(a, mask=np.array([True, True, False, True, True]))
    assert r['n'] == 3 and abs(r['within45'] - 2 / 3) < 1e-9


def test_dae_direction_and_exclusions():
    east, west = np.pi / 2, 3 * np.pi / 2
    tiles = [dae_tile(east, east), dae_tile(east, west), dae_tile(0, 0),
             dae_tile(east, east, new_r=1.),        # < 5 new-fire pixels
             dae_tile(None, east)]                  # no growth
    p, y, prev = dae_tile(east, east)               # no previous fire -> no growth vector
    tiles.append((p, np.where(disk(CENTER, 8), 1, 0).astype(np.int8), np.zeros_like(prev)))
    p, y, prev = stack(tiles)
    a = np.asarray(M().dae(p, y, prev), np.float64)
    assert a.shape == (6,)
    assert a[0] < np.deg2rad(10) and a[2] < np.deg2rad(10), np.rad2deg(a)
    assert a[1] > np.deg2rad(170), np.rad2deg(a)
    assert np.isnan(a[3:]).all(), np.rad2deg(a)


def test_dae_chance_is_permutation_null():
    phis = np.arange(24) * np.deg2rad(15)
    p, y, prev = stack([dae_tile(f, f, new_r=2.5, dist=6.) for f in phis])
    a = np.asarray(M().dae(p, y, prev), np.float64)
    assert (a < np.deg2rad(10)).all()                     # perfect predictions
    c = M().dae_chance(p, y, prev, n_perm=200, seed=0)
    assert 0.12 < c < 0.40, c                             # ~90/360 for isotropic growth
    assert c == M().dae_chance(p, y, prev, n_perm=200, seed=0)


# ---- calibration ------------------------------------------------------------------------------------

def test_ece_brier_hand_case():
    p, y = _one_tile([(0.03, 0), (0.05, 1), (0.5, 1), (0.52, 0), (0.97, 1)], fill_p=0.9)
    # 15 equal-width bins: {0.03, 0.05} bin 0, {0.5, 0.52} bin 7, {0.97} bin 14
    ece = 0.4 * abs(0.04 - 0.5) + 0.4 * abs(0.51 - 0.5) + 0.2 * abs(0.97 - 1)
    brier = np.mean(np.square(np.array([0.03, 0.05, 0.5, 0.52, 0.97]) - [0, 1, 1, 0, 1]))
    assert abs(M().ece(p, y, bins=15) - ece) < 1e-6
    assert abs(M().brier(p, y) - brier) < 1e-6


# ---- paired bootstrap ----------------------------------------------------------------------------------

def _pair(n=80, sig_a=2.0, sig_b=1.0, seed=7, nbins=256):
    _, y = scores(n=n, prevalence=0.03, seed=seed)
    pa, _ = scores(signal=sig_a, seed=seed + 1, y=y)
    pb, _ = scores(signal=sig_b, seed=seed + 2, y=y)
    m = M()
    edges = np.asarray(m.quantile_edges(np.r_[pa[y != -1], pb[y != -1]], nbins=nbins))
    return np.asarray(m.tile_hist(pa, y, edges)), np.asarray(m.tile_hist(pb, y, edges))


def test_bootstrap_identical_models():
    ha, _ = _pair()
    r = M().paired_bootstrap([ha], [ha.copy()], B=500, seed=0)
    assert r['delta'] == 0 and r['lo'] <= 0 <= r['hi'] and r['p'] > 0.5, r


def test_bootstrap_better_model():
    ha, hb = _pair()
    m = M()
    r = m.paired_bootstrap([ha], [hb], B=1000, seed=0)
    assert abs(r['delta'] - (m.hist_ap(ha) - m.hist_ap(hb))) < 1e-9
    assert 0 < r['lo'] <= r['delta'] <= r['hi'] and r['p'] < 0.05, r
    assert r == m.paired_bootstrap([ha], [hb], B=1000, seed=0)                 # seeded


def test_bootstrap_seed_mean_and_joint_resample():
    """seed 2 swaps A and B: per-seed deltas cancel in every replicate only if one group draw is
    applied jointly to all seeds"""
    ha, hb = _pair()
    groups = np.arange(len(ha)) // 4
    for g in (None, groups):
        r = M().paired_bootstrap([ha, hb], [hb, ha], groups=g, B=300, seed=0)
        assert max(abs(r['delta']), abs(r['lo']), abs(r['hi'])) < 1e-12, r


def test_bootstrap_groups_widen_ci():
    """tiles duplicated 5x within fire groups: cluster resampling must give a wider CI than i.i.d. tiles"""
    rng = np.random.default_rng(8)
    base = 30
    _, y = scores(n=base, prevalence=0.03, seed=8)
    pa, pb = np.empty_like(y, np.float32), np.empty_like(y, np.float32)
    for i in range(base):    # per-tile heterogeneity in which model is better
        pa[i] = scores(signal=rng.uniform(0.5, 3), seed=100 + i, y=y[i:i + 1])[0][0]
        pb[i] = scores(signal=rng.uniform(0.5, 3), seed=200 + i, y=y[i:i + 1])[0][0]
    rep = lambda a: np.repeat(a, 5, axis=0)  # noqa: E731
    pa, pb, y = rep(pa), rep(pb), rep(y)
    m = M()
    edges = np.asarray(m.quantile_edges(np.r_[pa[y != -1], pb[y != -1]], nbins=256))
    ha, hb = np.asarray(m.tile_hist(pa, y, edges)), np.asarray(m.tile_hist(pb, y, edges))
    tile = m.paired_bootstrap([ha], [hb], groups=None, B=1000, seed=0)
    grp = m.paired_bootstrap([ha], [hb], groups=np.repeat(np.arange(base), 5), B=1000, seed=0)
    assert abs(tile['delta'] - grp['delta']) < 1e-12
    assert grp['hi'] - grp['lo'] > 1.5 * (tile['hi'] - tile['lo']), (grp, tile)
