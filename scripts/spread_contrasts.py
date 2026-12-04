"""Paired-seed fire-group cluster bootstrap of band AP contrasts (val only).

Each contrast is scored on full val and on val_confirm (keys prefixed 'confirm:').
usage: python -m scripts.spread_contrasts [A-B ...]   writes reports/spread/contrasts.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from src import metrics as M
from src import spread as S

PAIRS = ['R5s-R5', 'R11-R5', 'R6-R5', 'R7-R6', 'R7-R7b', 'R7b-R6', 'R13-R5', 'R12c-R5']


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', nargs='*', default=PAIRS)
    pairs = parser.parse_args().pairs or PAIRS
    with np.load('data/ndws_val.npz') as f:
        x, y = f['x'], f['y']
    prev = x[:, 11]
    geo = S.geometry(prev)
    groups = np.asarray(json.loads(Path('data/splits/groups_val.json').read_text()))
    confirm = np.asarray(json.loads(Path('data/splits/val_halves.json').read_text())['val_confirm'])
    out = {}
    for variant, kw in (('main', {}), ('centre', dict(mask_centre=True))):
        t = S.target(y, prev, geo, **kw)
        for pair in pairs:
            a, b = pair.split('-')
            seeds = sorted({p.name for p in Path(f'runs/{a}').glob('s*') if (p/'probs_val.npy').exists()}
                           & {p.name for p in Path(f'runs/{b}').glob('s*') if (p/'probs_val.npy').exists()})
            pa = [np.load(f'runs/{a}/{s}/probs_val.npy').astype(np.float32) for s in seeds]
            pb = [np.load(f'runs/{b}/{s}/probs_val.npy').astype(np.float32) for s in seeds]
            edges = M.quantile_edges(np.concatenate([np.stack(pa), np.stack(pb)])[:, t != -1])
            ha = np.stack([M.tile_hist(p, t, edges) for p in pa])
            hb = np.stack([M.tile_hist(p, t, edges) for p in pb])
            for split, idx in (('', slice(None)), ('confirm:', confirm)):
                r = M.paired_bootstrap(ha[:, idx], hb[:, idx], groups[idx])
                per_seed = [S.band_ap(p[idx], t[idx])-S.band_ap(q[idx], t[idx]) for p, q in zip(pa, pb)]
                r.update(seeds=seeds, per_seed=[round(v, 4) for v in per_seed],
                         n_pos=int(sum(v > 0 for v in per_seed)))
                out[f'{split}{variant}:{pair}'] = r
                print(
                    split + variant,
                    pair,
                    json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}),
                    flush=True,
                )
    Path('reports/spread/contrasts.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
