"""convert Kaggle 'NDWS North America 2012-2023' tfrecords to the project npz layout (same as scripts/convert_data.py:
official clipping, invalid wind zeroed, rows flipped so row 0 = north; the flip was confirmed by elevation-block
overlap with NDWS: 91.6% of tiles match flipped, 0% as stored). writes data/ext/ext_{split}.npz"""

def main():
    import glob, json, sys
    from pathlib import Path
    import numpy as np
    from src.constants import DATA_STATS, INPUT_FEATURES
    from analysis.tfrec import records, parse

    ROOT = Path(__file__).resolve().parents[1]/'data/ext'
    log = {}
    for split in ('train','val','test'):
        files = sorted(glob.glob(str(ROOT/f'northamerica_2012-2023/{split}/*.tfrecord')))
        xs, ys = [], []
        for f in files:
            for r in records(f):
                d = parse(r)
                xs.append(np.stack([d[k].reshape(64,64) for k in INPUT_FEATURES]))
                ys.append(d['FireMask'].reshape(64,64))
        raw = np.stack(xs).astype(np.float32); y = np.stack(ys)
        invalid = (raw[:,5] < 0) | (raw[:,5] > 360) | (raw[:,8] < 0)
        raw[:,5][invalid] = 0; raw[:,8][invalid] = 0
        x = np.empty(raw.shape,np.float16)
        for i, k in enumerate(INPUT_FEATURES):
            lo, hi, _, _ = DATA_STATS[k]
            x[:,i] = np.clip(raw[:,i],lo,hi)[:,::-1]
        y = y[:,::-1].astype(np.int8)
        assert (
            np.isfinite(x).all()
            and np.isin(np.unique(y), [-1, 0, 1]).all()
            and np.isin(np.unique(x[:, 11]), [-1, 0, 1]).all()
        )
        np.savez(ROOT/f'ext_{split}.npz',x=x,y=y)
        obs = y != -1
        log[split] = dict(
            n=len(x),
            files=len(files),
            invalid_wind_px=int(invalid.sum()),
            pos_rate=float((y == 1).sum() / obs.sum()),
            tiles_with_prev_fire=float((x[:, 11] == 1).any((1, 2)).mean()),
        )
        print(split,log[split],flush=True)
    (ROOT/'ext_convert_log.json').write_text(json.dumps(log,indent=1))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
