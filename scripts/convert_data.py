import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
from zarr.storage import ZipStore

from src.constants import DATA_STATS, INPUT_FEATURES


COUNTS = {'train': 14979, 'val': 1877, 'test': 1689}
FRAME = 'row0=north (flipped from HF mirror, D-015)'


def convert_split(split, raw_dir, out_dir):
    source = 'eval' if split == 'val' else split
    path = Path(raw_dir)/f'{source}.zarr.zip'
    with ZipStore(path, mode='r') as store:
        ds = xr.open_zarr(store, group=f'{source}.zarr', chunks=None,
                          mask_and_scale=False, consolidated=False)
        n = ds.sizes['time']
        if n != COUNTS[split]:
            raise ValueError(f'{split}: expected {COUNTS[split]} tiles, got {n}')
        x = np.empty((n, 12, 64, 64), dtype=np.float16)
        th = ds['th'].transpose('time', 'y', 'x').values
        vs = ds['vs'].transpose('time', 'y', 'x').values
        invalid = (th < 0) | (th > 360) | (vs < 0)
        invalid_count = int(invalid.sum())
        del th, vs
        counts = {}
        for i, name in enumerate(INPUT_FEATURES):
            raw = ds[name].transpose('time', 'y', 'x').values
            if raw.shape != (n, 64, 64):
                raise ValueError(f'{split}/{name}: unexpected shape {raw.shape}')
            lo, hi, _, _ = DATA_STATS[name]
            counts[name] = {
                'clipped_px': int(np.count_nonzero((raw < lo) | (raw > hi))),
                'invalid_wind_px': invalid_count if name in ('th', 'vs') else 0,
            }
            if name in ('th', 'vs'):
                raw[invalid] = 0
            # mirror rows run south to north; bearings stay in geographic coordinates
            x[:, i] = np.clip(raw, lo, hi)[:, ::-1, :]
            if not np.isfinite(x[:, i]).all():
                raise ValueError(f'{split}/{name}: nonfinite float16 inputs')
        raw_y = ds['FireMask'].transpose('time', 'y', 'x').values
        values = np.unique(raw_y)
        if raw_y.shape != (n, 64, 64) or not np.isin(values, [-1, 0, 1]).all():
            raise ValueError(f'{split}: invalid FireMask shape/values: {raw_y.shape}, {values}')
        y = raw_y[:, ::-1, :].astype(np.int8)
        if not np.isin(x[:, 11], [-1, 0, 1]).all():
            raise ValueError(f'{split}: invalid PrevFireMask values')
        ds.close()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir/f'ndws_{split}.npz', x=x, y=y)
    log_path = out_dir/'convert_log.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log[split] = {'n': n, 'channels': counts, 'invalid_wind_px': invalid_count,
                  'frame': FRAME,
                  'clipped_count_basis': 'raw values before invalid-wind replacement'}
    log_path.write_text(json.dumps(log, indent=2)+'\n')
    print(f'{split}: N={n}, x={x.shape} {x.dtype}, y={y.shape} {y.dtype}, '
          f'labels={values.astype(int).tolist()}, invalid_wind_px={invalid_count}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', default='data/raw_hf/data')
    parser.add_argument('--out-dir', default='data')
    parser.add_argument('--splits', nargs='+', choices=COUNTS, default=list(COUNTS))
    args = parser.parse_args()
    for split in args.splits:
        convert_split(split, args.raw_dir, args.out_dir)


if __name__ == '__main__':
    main()
