"""Build a copy of NDWS with spotting removed from the labels.

A next-day fire pixel counts as spotting when its 8-connected component in
(today's fire | tomorrow's fire) touches no pixel burning today. Those pixels become
-1 (unlabelled), so the loss and pixel AP skip them. Inputs are unchanged.
Test labels are never read: the test file is symlinked as is (training only loads its x).
Writes <out>/data/ndws_{train,val}.npz, symlinks ndws_test.npz and splits/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label


def drop_spotting(x, y):
    prev = x[:, 11] == 1
    y = y.copy()
    burn = prev | (y == 1)
    n_spot = 0
    for i in range(len(y)):
        lab, _ = label(burn[i], structure=np.ones((3, 3)))
        keep = np.unique(lab[prev[i]])
        spot = (y[i] == 1) & ~np.isin(lab, keep)
        n_spot += int(spot.sum())
        y[i][spot] = -1
    return y, n_spot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data')
    ap.add_argument('--out', default='conn')
    args = ap.parse_args()
    src, out = Path(args.src).resolve(), Path(args.out)/'data'
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in ('train', 'val'):
        with np.load(src/f'ndws_{split}.npz') as f:
            x, y = f['x'], f['y']
        y2, n_spot = drop_spotting(x, y)
        np.savez(out/f'ndws_{split}.npz', x=x, y=y2)
        n_pos = int((y == 1).sum())
        stats[split] = dict(tiles=len(y), positives=n_pos, spotting=n_spot, frac=n_spot/n_pos,
                            tiles_with_spotting=int(((y == 1) & (y2 == -1)).any(axis=(1, 2)).sum()))
        print(split, json.dumps(stats[split]), flush=True)
    for name in ('ndws_test.npz', 'splits'):
        link = out/name
        if not link.exists():
            link.symlink_to(src/name)
    (out/'filter_stats.json').write_text(json.dumps(stats, indent=1)+'\n')


if __name__ == '__main__':
    main()
