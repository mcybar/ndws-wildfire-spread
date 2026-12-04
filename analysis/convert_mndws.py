"""convert mNDWS (Hulsey 2024, Kaggle georgehulsey/modified-next-day-wildfire-spread; western US 2015-2023, 500 m,
VIIRS fire masks) to the NDWS 12-channel layout at 1 km, for PRETRAINING only.
- 64x64 @ 500 m -> 32x32 @ 1 km: 2x2 mean for covariates, 2x2 max for fire masks (no -1 cells)
- direct: elevation, pdsi, NDVI, pr, sph (avg_sph), erc; tmmx <- tmp_75 + 273.15 (median checked vs NDWS, see log)
- blanked to the NDWS mean (z = 0 after features()): tmmn (no daily-min analogue), population (different source),
  wind: vs = 0 -> u = v = 0 in to_phys (wdir convention unknown; wind carried no signal in NDWS anyway)
- official NDWS clipping (DATA_STATS). rows flipped so row 0 = north, as for the NA extension: on the first eval
  file, elevation matches NDWS at RMSE/std 0.18 median flipped vs 0.50 as stored (analysis/mndws_overlap.py)
writes data/mndws/mndws_{train,eval,test}.npz (x float16 (N,12,32,32), y int8 (N,32,32))"""

def main():
    import glob, json, sys
    from pathlib import Path
    import numpy as np
    ROOT = Path(__file__).resolve().parents[1]
    from src.constants import DATA_STATS, INPUT_FEATURES
    from analysis.tfrec import records, parse

    SRC = (
        Path.home()
        / '.cache/kagglehub/datasets/georgehulsey/modified-next-day-wildfire-spread/versions/1/ndws_western_dataset'
    )
    OUT = ROOT/'data/mndws'
    mean = {k: DATA_STATS[k][2] for k in INPUT_FEATURES}
    pool = lambda a, f: f(a.reshape(*a.shape[:-2],32,2,32,2),axis=(-3,-1))

    log = {}
    for split in ('train','eval','test'):
        xs, ys = [], []
        for f in sorted(glob.glob(str(SRC/f'cleaned_{split}_*.tfrecord'))):
            for r in records(f):
                d = {k: np.asarray(v,np.float32).reshape(64,64) for k, v in parse(r).items()}
                ch = dict(elevation=d['elevation'],pdsi=d['pdsi'],NDVI=d['NDVI'],pr=d['pr'],sph=d['avg_sph'],
                          th=np.zeros((64,64),np.float32),tmmn=np.full((64,64),mean['tmmn'],np.float32),
                          tmmx=d['tmp_75']+273.15,vs=np.zeros((64,64),np.float32),erc=d['erc'],
                          population=np.full((64,64),mean['population'],np.float32))
                xs.append(
                    np.stack(
                        [pool(ch[k], np.mean) for k in INPUT_FEATURES[:-1]] + [pool(d['viirs_PrevFireMask'], np.max)]
                    )
                )
                ys.append(pool(d['viirs_FireMask'],np.max))
        raw = np.stack(xs); y = np.stack(ys).astype(np.int8)
        x = np.empty(raw.shape,np.float16)
        for i, k in enumerate(INPUT_FEATURES):
            lo, hi, _, _ = DATA_STATS[k]
            x[:,i] = np.clip(raw[:,i],lo,hi)[:,::-1]
        y = y[:,::-1].copy()
        assert np.isfinite(x).all() and np.isin(np.unique(y),[0,1]).all()
        OUT.mkdir(exist_ok=True,parents=True)
        np.savez(OUT/f'mndws_{split}.npz',x=x,y=y)
        log[split] = dict(
            n=len(x),
            pos_rate=float(y.mean()),
            prev_rate=float((x[:, 11] == 1).mean()),
            tiles_with_prev=float((x[:, 11] == 1).any((1, 2)).mean()),
            p_fire_centre_2x2=float(y[:, 15:17, 15:17].mean()),
            median={k: float(np.median(x[:, i].astype(np.float32))) for i, k in enumerate(INPUT_FEATURES[:-1])},
        )
        print(split,json.dumps(log[split]),flush=True)
    (OUT/'convert_log.json').write_text(json.dumps(log,indent=1))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
