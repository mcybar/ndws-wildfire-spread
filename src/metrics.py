import numpy as np
from scipy.ndimage import binary_dilation
from sklearn.metrics import average_precision_score, precision_recall_curve


def ap_pooled(p, y):
    observed = np.asarray(y) != -1
    labels = np.asarray(y)[observed]
    if labels.size == 0:
        return float('nan')
    if not np.any(labels == 1):
        return 0.0
    return float(average_precision_score(labels, np.asarray(p)[observed]))


def _annulus(prev, radius):
    yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
    disk = (xx*xx+yy*yy <= radius*radius)[None]
    return binary_dilation(prev == 1, structure=disk) & (prev == 0)


def ap_new(p, y, prev, dilate=10):
    prev = np.asarray(prev)
    keep = _annulus(prev, dilate) & (np.asarray(y) != -1)
    excluded = int(np.count_nonzero(~np.any(prev == 1, axis=(-2, -1))))
    return ap_pooled(p, np.where(keep, y, -1)), excluded


def f1_opt_threshold(p, y):
    keep = np.asarray(y) != -1
    labels = np.asarray(y)[keep]
    if not np.any(labels == 1):
        return float('inf')
    precision, recall, thresholds = precision_recall_curve(labels, np.asarray(p)[keep])
    f1 = np.divide(2*precision*recall, precision+recall,
                   out=np.zeros_like(precision), where=precision+recall > 0)
    return float(thresholds[np.argmax(f1[:-1])])


def threshold_metrics(p, y, thr):
    y = np.asarray(y)
    observed = y != -1
    pred = (np.asarray(p) >= thr) & observed
    truth = y == 1
    tp = int(np.count_nonzero(pred & truth))
    n_pred = int(pred.sum())
    n_true = int(truth.sum())
    precision = tp/n_pred if n_pred else 0.0
    recall = tp/n_true if n_true else 0.0
    union = n_pred+n_true-tp
    return dict(precision=precision, recall=recall,
                f1=2*tp/(n_pred+n_true) if n_pred+n_true else 0.0,
                iou=tp/union if union else 0.0,
                area_ratio=n_pred/n_true if n_true else (float('inf') if n_pred else 0.0))


def _growth_vectors(p, y, prev, min_new, annulus, annulus_mask=None):
    p, y, prev = np.asarray(p), np.asarray(y), np.asarray(prev)
    old = prev == 1
    # plan 5.4 defines the true centroid and min_new over the whole tile
    new = (y == 1) & (prev == 0)
    # a supplied mask is the annulus at this radius, shared across model scores
    if annulus_mask is None:
        annulus_mask = _annulus(prev, annulus)
    candidates = annulus_mask & (y != -1)
    n, height, width = y.shape
    coords = np.indices((height, width)).reshape(2, -1).T
    n_old, n_new = old.sum(axis=(1, 2)), new.sum(axis=(1, 2))
    # the oracle count is restricted to observed new fire in the annulus
    k = (new & candidates).sum(axis=(1, 2))
    scores = np.where(candidates, p, -np.inf).reshape(n, -1)
    # shared seeded tie order avoids a north-west bias for quantized scores
    order = np.lexsort((np.random.default_rng(0).random(scores.shape), -scores), axis=1)
    selected = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(selected, order, np.arange(height*width)[None] < k[:, None], axis=1)
    origin = old.reshape(n, -1) @ coords/np.maximum(n_old[:, None], 1)
    g = new.reshape(n, -1) @ coords/np.maximum(n_new[:, None], 1)-origin
    pred = selected @ coords/np.maximum(k[:, None], 1)-origin
    g_norm, p_norm = np.linalg.norm(g, axis=1), np.linalg.norm(pred, axis=1)
    # plan 5.4 excludes subpixel true or predicted growth vectors
    keep = (n_old > 0) & (n_new >= min_new) & (k > 0) & (g_norm >= 1) & (p_norm >= 1)
    return g[keep]/g_norm[keep, None], pred[keep]/p_norm[keep, None], keep


def dae(p, y, prev, min_new=5, annulus=10, *, annulus_mask=None):
    g, pred, keep = _growth_vectors(p, y, prev, min_new, annulus, annulus_mask)
    angles = np.full(np.asarray(y).shape[0], np.nan)
    angles[keep] = np.arccos(np.clip(np.sum(g*pred, axis=1), -1, 1))
    return angles


def dae_summary(angles, mask=None):
    angles = np.asarray(angles)
    keep = np.isfinite(angles)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    deg = np.rad2deg(angles[keep])
    return dict(median_deg=float(np.median(deg)) if deg.size else float('nan'),
                within45=float(np.mean(deg <= 45+1e-10)) if deg.size else float('nan'),
                n=int(deg.size))


def dae_chance(p, y, prev, n_perm=200, seed=0, *, annulus_mask=None):
    g, pred, keep = _growth_vectors(p, y, prev, 5, 10, annulus_mask)
    n = g.shape[0]
    if n == 0:
        return float('nan')
    rng = np.random.default_rng(seed)
    indices = rng.permuted(np.broadcast_to(np.arange(n), (n_perm, n)), axis=1)
    cosines = np.einsum('nd,bnd->bn', g, pred[indices])
    return float(np.mean(cosines >= np.cos(np.pi/4)-1e-12))


def ece(p, y, bins=15):
    keep = np.asarray(y) != -1
    scores = np.asarray(p)[keep].astype(np.float64)
    labels = np.asarray(y)[keep]
    if scores.size == 0:
        return float('nan')
    index = np.minimum((scores*bins).astype(int), bins-1)
    count = np.bincount(index, minlength=bins)
    error = np.bincount(index, weights=scores-labels, minlength=bins)
    return float(np.abs(error[count > 0]).sum()/scores.size)


def brier(p, y):
    keep = np.asarray(y) != -1
    return (
        float(np.mean((np.asarray(p)[keep].astype(np.float64) - np.asarray(y)[keep]) ** 2))
        if np.any(keep)
        else float('nan')
    )


def quantile_edges(scores, nbins=1024):
    # finer upper-tail quantiles keep rare-fire AP accurate with 1024 bins
    q = 1-(1-np.linspace(0, 1, nbins+1))**4
    edges = np.quantile(np.asarray(scores).ravel(), q)
    # duplicate edges preserve ties; open endpoints also cover held-out scores
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def tile_hist(p, y, edges):
    p, y = np.asarray(p), np.asarray(y)
    n, nbins = y.shape[0], len(edges)-1
    keep = y != -1
    bins = np.searchsorted(edges[1:-1], p[keep], side='right')
    tile = np.broadcast_to(np.arange(n)[:, None, None], y.shape)[keep]
    label = (y[keep] == 0).astype(int)
    index = (tile*2+label)*nbins+bins
    return np.bincount(index, minlength=n*2*nbins).reshape(n, 2, nbins).astype(np.int32)


def _hist_ap(h):
    h = np.asarray(h, dtype=np.float64)[..., ::-1]
    tp = np.cumsum(h[..., 0, :], axis=-1)
    total = np.cumsum(h.sum(axis=-2), axis=-1)
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    n_pos = h[..., 0, :].sum(axis=-1)
    numerator = np.sum(precision*h[..., 0, :], axis=-1)
    return np.divide(numerator, n_pos, out=np.zeros_like(numerator), where=n_pos > 0)


def hist_ap(h):
    h = np.asarray(h)
    return float(_hist_ap(h.reshape(-1, 2, h.shape[-1]).sum(axis=0)))


def paired_bootstrap(hA, hB, groups=None, B=2000, seed=0):
    a, b = np.asarray(hA), np.asarray(hB)
    n = a.shape[1]
    if groups is None:
        groups = np.arange(n)
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = int(group_index.max())+1
    h = np.stack((a, b), axis=1).transpose(2, 1, 0, 3, 4)
    grouped = np.zeros((n_groups, *h.shape[1:]), dtype=np.float64)
    np.add.at(grouped, group_index, h)
    rng = np.random.default_rng(seed)
    # each group draw is shared by both arms and every paired seed
    weights = rng.multinomial(n_groups, np.full(n_groups, 1/n_groups), size=B)
    draws = (weights @ grouped.reshape(n_groups, -1)).reshape(B, *grouped.shape[1:])
    ap = _hist_ap(draws)
    delta = np.mean(ap[:, 0]-ap[:, 1], axis=-1)
    point = _hist_ap(grouped.sum(axis=0))
    lo, hi = np.quantile(delta, [0.025, 0.975])
    pvalue = min(1.0, 2*min(np.mean(delta <= 0), np.mean(delta >= 0)))
    return dict(delta=float(np.mean(point[0]-point[1])), lo=float(lo), hi=float(hi), p=float(pvalue))
