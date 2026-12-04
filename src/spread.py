"""Spread-of-existing-fire metrics (GOALS.md, refined goal 2026-11-07).

Target cells: observed cells not burning today (prev != 1) within `km` of today's fire.
Positives are newly burned cells there; spotting beyond the band, cells already burning
and label -1 are dropped. 1 px = 1 km. Bearings: clockwise from north, rows grow south.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from sklearn.metrics import precision_recall_curve

from src.metrics import ap_pooled

SECTORS = 8
CENTRE = (32, 31)


def geometry(prev):
    # per cell: distance to nearest burning pixel and the outward unit vector from it
    fire = np.asarray(prev) == 1
    n, h, w = fire.shape
    dist = np.full((n, h, w), np.inf, dtype=np.float32)
    u = np.zeros((n, 2, h, w), dtype=np.float32)
    near = np.zeros((n, 2, h, w), dtype=np.int16)
    rows, cols = np.indices((h, w))
    for i in np.flatnonzero(fire.any(axis=(1, 2))):
        d, (r, c) = distance_transform_edt(~fire[i], return_indices=True)
        dist[i] = d
        near[i] = r, c
        u[i] = np.stack([rows-r, cols-c])/np.maximum(d, 1e-9)
    bearing = np.mod(np.arctan2(u[:, 1], -u[:, 0]), 2*np.pi)
    sector = (np.floor(bearing/(2*np.pi/SECTORS)+0.5).astype(np.int64)) % SECTORS
    return dict(dist=dist, u=u, near=near, bearing=bearing, sector=sector)


def centre_mask(shape, radius=2):
    m = np.zeros(shape[-2:], dtype=bool)
    m[CENTRE[0]-radius:CENTRE[0]+radius+1, CENTRE[1]-radius:CENTRE[1]+radius+1] = True
    return m


def target(y, prev, geo, km=5, rule='band', mask_centre=False):
    """Labels for the spread task: 1 advance, 0 no advance, -1 ignored."""
    y, prev = np.asarray(y), np.asarray(prev)
    cand = (prev != 1) & (y != -1) & (geo['dist'] > 0)
    if rule == 'band':
        cand &= geo['dist'] <= km
        t = np.where(cand, y, -1)
    elif rule == 'connected':
        # new fire counts only if tomorrow's burned area links it to today's fire
        cand &= geo['dist'] <= 2*km
        t = np.where(cand, y, -1)
        burn = (y == 1) | (prev == 1)
        for i in range(len(y)):
            lab, _ = label(burn[i], structure=np.ones((3, 3)))
            keep = np.unique(lab[prev[i] == 1])
            spot = (y[i] == 1) & ~np.isin(lab, keep[keep > 0])
            t[i][spot] = -1
    else:
        raise ValueError(rule)
    if mask_centre:
        t = np.where(centre_mask(y.shape)[None], -1, t)
    return t


def band_ap(p, t):
    return ap_pooled(p, t)


def budget_recall(p, t, frac=0.2):
    # per fire: crews cover the top `frac` of that tile's candidate cells by score
    p, t = np.asarray(p, dtype=np.float64), np.asarray(t)
    n = len(t)
    cand = (t != -1).reshape(n, -1)
    s = np.where(cand, p.reshape(n, -1), -np.inf)
    # seeded jitter breaks ties without a raster-order bias
    s = s+np.random.default_rng(0).random(s.shape)*1e-9
    k = np.ceil(frac*cand.sum(1)).astype(np.int64)
    rank = np.argsort(np.argsort(-s, axis=1), axis=1)
    covered = (rank < k[:, None]) & cand
    pos = (t == 1).reshape(n, -1)
    return float((covered & pos).sum()/max(pos.sum(), 1))


def precision_at_recall(p, t, r=0.8):
    keep = np.asarray(t) != -1
    lab = np.asarray(t)[keep]
    if not lab.any():
        return float('nan')
    prec, rec, _ = precision_recall_curve(lab, np.asarray(p)[keep])
    return float(prec[rec >= r].max())


def growing(t, min_new=5):
    return (np.asarray(t) == 1).sum(axis=(1, 2)) >= min_new


def direction(p, t, geo, min_new=5):
    """Angle between true and predicted net direction of advance, per growing tile (deg).

    True vector = sum of outward unit vectors of new cells; predicted = score-weighted sum
    over candidate cells minus the same sum for a constant score, so ring geometry cancels.
    """
    t = np.asarray(t)
    cand = t != -1
    u = geo['u']
    w_true = (t == 1).astype(np.float64)
    pc = np.where(cand, np.asarray(p, dtype=np.float64), 0)
    mean_p = pc.sum((1, 2))/np.maximum(cand.sum((1, 2)), 1)
    w_pred = np.where(cand, pc-mean_p[:, None, None], 0)
    T = np.einsum('nhw,nchw->nc', w_true, u)
    P = np.einsum('nhw,nchw->nc', w_pred, u)
    tn, pn = np.linalg.norm(T, axis=1), np.linalg.norm(P, axis=1)
    keep = growing(t, min_new) & (tn >= 1) & (pn > 0)
    ang = np.full(len(t), np.nan)
    ang[keep] = np.degrees(np.arccos(np.clip((T[keep]*P[keep]).sum(1)/(tn[keep]*pn[keep]), -1, 1)))
    return ang


def sectors(p, t, geo, thr):
    """Per tile x sector: true new-cell count and advance distance, predicted expected count and distance."""
    t = np.asarray(t)
    n = len(t)
    cand = t != -1
    sec = geo['sector']
    oh = np.stack([(sec == s) & cand for s in range(SECTORS)], axis=1)  # n,S,h,w
    new = (t == 1)[:, None]
    p = np.asarray(p, dtype=np.float64)[:, None]
    d = geo['dist'][:, None]
    true_n = (oh & new).sum((2, 3))
    pred_n = np.where(oh, p, 0).sum((2, 3))
    true_d = np.where(oh & new, d, 0).max((2, 3))
    pred_d = np.where(oh & (p >= thr), d, 0).max((2, 3))
    return dict(true_n=true_n, pred_n=pred_n, true_d=true_d, pred_d=pred_d)


def sector_scores(p, t, geo, thr, min_new=5):
    s = sectors(p, t, geo, thr)
    g = growing(t, min_new)
    tn, pn = s['true_n'][g], s['pred_n'][g]
    # seeded jitter for ties in the predicted ranking
    pn = pn+np.random.default_rng(0).random(pn.shape)*1e-12
    best = tn == tn.max(1, keepdims=True)
    order = np.argsort(-pn, axis=1)
    top1 = best[np.arange(len(best)), order[:, 0]]
    top2 = top1 | best[np.arange(len(best)), order[:, 1]]
    dist_err = np.abs(s['pred_d'][g]-s['true_d'][g])
    # chance: a random sector ordering
    chance1 = float((best.sum(1)/SECTORS).mean()) if len(best) else float('nan')
    return dict(
        n_tiles=int(g.sum()),
        top1=float(top1.mean()),
        top2=float(top2.mean()),
        top1_chance=chance1,
        dist_mae_km=float(dist_err.mean()),
        dist_mae_head_km=float(np.abs(s['pred_d'][g] - s['true_d'][g])[np.arange(len(best)), tn.argmax(1)].mean()),
    )


def f1_threshold(p, t):
    keep = np.asarray(t) != -1
    lab = np.asarray(t)[keep]
    prec, rec, thr = precision_recall_curve(lab, np.asarray(p)[keep])
    f1 = np.divide(2*prec*rec, prec+rec, out=np.zeros_like(prec), where=prec+rec > 0)
    return float(thr[np.argmax(f1[:-1])])


def f1_at(p, t, thr):
    keep = np.asarray(t) != -1
    lab, hit = np.asarray(t)[keep] == 1, np.asarray(p)[keep] >= thr
    tp = (lab & hit).sum()
    return float(2*tp/max(lab.sum()+hit.sum(), 1))


def evaluate(p, y, prev, geo, km=5, rule='band', mask_centre=False, thr=None, search=None):
    """All spread metrics. `thr` for sector distances is chosen by F1 on `search` tiles if not given."""
    t = target(y, prev, geo, km, rule, mask_centre)
    if thr is None:
        idx = np.arange(len(t)) if search is None else np.asarray(search)
        thr = f1_threshold(np.asarray(p)[idx], t[idx])
    ang = direction(p, t, geo)
    ok = np.isfinite(ang)
    out = dict(band_ap=band_ap(p, t), recall_top10=budget_recall(p, t, 0.1),
               recall_top20=budget_recall(p, t, 0.2), prec_at_r80=precision_at_recall(p, t, 0.8),
               base_rate=float((t == 1).sum()/max((t != -1).sum(), 1)),
               dir_median_deg=float(np.median(ang[ok])) if ok.any() else float('nan'),
               dir_within45=float(np.mean(ang[ok] <= 45)) if ok.any() else float('nan'),
               dir_n=int(ok.sum()), f1=f1_at(p, t, thr), thr=thr)
    out.update(sector_scores(p, t, geo, thr))
    return out


def rule_features(x, geo, terrain=False):
    """Per-cell features for the rule-of-thumb baselines: distance, downwind cosine, wind-weighted cosine
    (+ rise from the nearest burning cell per km for the upslope rule)."""
    from src.data import tile_speed, wind_to_angle
    theta, speed = wind_to_angle(x), tile_speed(x)
    wind = np.stack([-np.cos(theta), np.sin(theta)], 1)[:, :, None, None]  # (drow, dcol), blowing TO
    cos_w = (geo['u']*wind).sum(1)
    d = np.where(np.isfinite(geo['dist']), geo['dist'], 99)
    f = [d, cos_w, cos_w*speed[:, None, None]]
    if terrain:
        elev = x[:, 0].astype(np.float32)
        n = len(x)
        src = elev[np.arange(n)[:, None, None], geo['near'][:, 0], geo['near'][:, 1]]
        rise = (elev-src)/np.maximum(d, 1)/100  # per 100 m per km
        f += [rise, rise*np.maximum(cos_w, 0)]
    return np.stack(f, -1)


def fit_rule(x, y, geo, terrain=False, km=5, max_cells=400_000, seed=0):
    from sklearn.linear_model import LogisticRegression
    t = target(y, x[:, 11], geo, km)
    F = rule_features(x, geo, terrain)
    keep = t != -1
    X, Y = F[keep], t[keep]
    idx = np.random.default_rng(seed).choice(len(Y), min(max_cells, len(Y)), replace=False)
    return LogisticRegression(max_iter=1000).fit(X[idx], Y[idx])


def predict_rule(model, x, geo, terrain=False):
    F = rule_features(x, geo, terrain)
    return model.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(F.shape[:-1]).astype(np.float32)
