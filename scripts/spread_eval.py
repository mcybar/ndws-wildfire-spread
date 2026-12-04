"""Score every run's val maps and the spread baselines on the spread-of-existing-fire metrics.

Val only (test labels stay sealed). Writes reports/spread/val_rows.json and val_rows.md.
Sector-distance thresholds are picked by F1 on val_search and reused for val_confirm / full val.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src import spread as S

VARIANTS = {'main': dict(km=5), 'centre': dict(km=5, mask_centre=True),
            'km3': dict(km=3), 'connected': dict(rule='connected')}
KEYS = ['band_ap', 'f1', 'recall_top10', 'recall_top20', 'prec_at_r80', 'dir_median_deg', 'dir_within45',
        'top1', 'top2', 'dist_mae_km', 'dist_mae_head_km']


def score(p, y, prev, geo, halves, variants):
    out = {}
    for name in variants:
        kw = VARIANTS[name]
        search, confirm = halves['val_search'], halves['val_confirm']
        t = S.target(y, prev, geo, **kw)
        thr = S.f1_threshold(p[search], t[search])
        full = S.evaluate(p, y, prev, geo, thr=thr, **kw)
        sub = {k: v[confirm] for k, v in geo.items()}
        conf = S.evaluate(p[confirm], y[confirm], prev[confirm], sub, thr=thr, **kw)
        out[name] = dict(full=full, confirm=conf)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--variants', default='main,centre,km3,connected')
    ap.add_argument('--rows', default='')
    # val labels always come from --root; these point the runs and the rule fits elsewhere
    ap.add_argument('--runs', default=None)
    ap.add_argument('--train-root', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    root = Path(args.root)
    runs = Path(args.runs) if args.runs else root/'runs'
    variants = args.variants.split(',')
    with np.load(root/'data/ndws_val.npz') as f:
        xv, yv = f['x'], f['y']
    halves = {k: np.asarray(v) for k, v in json.loads((root/'data/splits/val_halves.json').read_text()).items()}
    prev = xv[:, 11]
    geo = S.geometry(prev)
    results = {}

    # baselines: distance ring, downwind rule, downwind+upslope rule (rules fit on train)
    with np.load(Path(args.train_root or root)/'data/ndws_train.npz') as f:
        xt, yt = f['x'], f['y']
    geo_t = S.geometry(xt[:, 11])
    base = {'B_dist': 1/(1+np.where(np.isfinite(geo['dist']), geo['dist'], 99))}
    for name, terrain in (('B_downwind', False), ('B_downwind_upslope', True)):
        m = S.fit_rule(xt, yt, geo_t, terrain)
        base[name] = S.predict_rule(m, xv, geo, terrain)
        print(name, 'coef', np.round(m.coef_, 3).tolist(), flush=True)
    for name, p in base.items():
        results[name] = {'s0': score(p.astype(np.float32), yv, prev, geo, halves, variants)}
        print(name, json.dumps({k: round(results[name]['s0']['main']['full'][k], 4) for k in KEYS}), flush=True)

    rows = args.rows.split(',') if args.rows else sorted(p.name for p in runs.iterdir() if p.is_dir())
    for row in rows:
        maps = {}
        for sd in sorted((runs/row).glob('s*')):
            f = sd/'probs_val.npy'
            if f.exists():
                maps[sd.name] = np.load(f).astype(np.float32)
        if not maps:
            continue
        results[row] = {s: score(p, yv, prev, geo, halves, variants) for s, p in maps.items()}
        if len(maps) > 1:
            results[row]['ens'] = score(np.mean(list(maps.values()), 0), yv, prev, geo, halves, variants)
        print(
            row,
            len(maps),
            json.dumps({k: round(results[row][next(iter(maps))]['main']['full'][k], 4) for k in KEYS}),
            flush=True,
        )

    out = Path(args.out) if args.out else root/'reports/spread'
    out.mkdir(parents=True, exist_ok=True)
    (out/'val_rows.json').write_text(json.dumps(results, indent=1))
    # markdown: seed mean for each row, main variant, full val
    lines = ['| row | seeds | ' + ' | '.join(KEYS) + ' |', '|' + '---|'*(len(KEYS)+2)]
    for row, r in results.items():
        seeds = [s for s in r if s != 'ens']
        vals = [np.mean([r[s]['main']['full'][k] for s in seeds]) for k in KEYS]
        lines.append(f'| {row} | {len(seeds)} | ' + ' | '.join(f'{v:.4f}' for v in vals) + ' |')
        if 'ens' in r:
            lines.append(
                f'| {row} ens | {len(seeds)} | ' + ' | '.join(f"{r['ens']['main']['full'][k]:.4f}" for k in KEYS) + ' |'
            )
    (out/'val_rows.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
