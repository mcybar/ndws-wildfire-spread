"""pool the extension's three splits, drop every tile overlapping an NDWS val/test location (any day/year),
report how many are exact NDWS tile-day copies, check channel scale vs NDWS train. -> data/ext/ext_clean.npz"""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np
    from src.constants import INPUT_FEATURES
    from analysis.dedup import Index

    D = Path(__file__).resolve().parents[1]/'data'
    parts = [np.load(D/f'ext/ext_{s}.npz') for s in ('train','val','test')]
    x = np.concatenate([p['x'] for p in parts]); y = np.concatenate([p['y'] for p in parts])
    nd = {s: np.load(D/f'ndws_{s}.npz')['x'] for s in ('train','val','test')}
    held = Index(np.concatenate([nd['val'][:,0],nd['test'][:,0]]))
    hit, _ = held.overlaps(x[:,0])
    tr_hit, partner = Index(nd['train'][:,0]).overlaps(x[:,0])
    # exact NDWS tile-day copy: zero shift onto an NDWS train tile with identical PrevFireMask and tmmx
    same = np.zeros(len(x),bool)
    for a, ps in enumerate(partner):
        for t, dr, dc in ps:
            if (
                dr == 0
                and dc == 0
                and np.array_equal(x[a, 11], nd['train'][t, 11])
                and np.allclose(x[a, 7], nd['train'][t, 7], atol=0.5)
            ):
                same[a] = True; break
    keep = ~hit
    rep = dict(
        n_ext=len(x),
        overlap_ndws_valtest=int(hit.sum()),
        overlap_ndws_train_only=int((tr_hit & ~hit).sum()),
        exact_ndws_train_tile_day=int(same.sum()),
        new_locations=int((~hit & ~tr_hit).sum()),
        kept=int(keep.sum()),
    )
    # per-channel median ratio vs NDWS train (catches the WorldPop population change)
    xt = nd['train'][::10].astype(np.float32); xk = x[keep][::10].astype(np.float32)
    rep['median_ext_vs_ndws'] = {
        k: [float(np.median(xk[:, i])), float(np.median(xt[:, i]))] for i, k in enumerate(INPUT_FEATURES)
    }
    rep['pos_rate_kept'] = float((y[keep] == 1).sum()/(y[keep] != -1).sum())
    print(json.dumps(rep,indent=1))
    np.savez(D/'ext/ext_clean.npz',x=x[keep],y=y[keep],same_tile_day=same[keep])
    (D/'ext/ext_clean_log.json').write_text(json.dumps(rep,indent=1))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
