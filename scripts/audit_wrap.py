"""A8: FROM-direction wrap signatures; test labels remain sealed."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.audit_wind import growth_angles, wrap
from src.data import wind_to_angle
from src.evaluate import load_inputs


SECTORS = ('N','NE','E','SE','S','SW','W','NW')


def audit(x, y=None):
    th = x[:,5].astype(np.float32)
    valid = x[:,8] > 0
    north = valid & ((th <= 30) | (th >= 330))
    opposite = valid & (th >= 120) & (th <= 240)
    has_north = north.any(axis=(1,2))
    streak = has_north & opposite.any(axis=(1,2))
    has_wind = valid.any(axis=(1,2))
    span = np.where(has_wind,
                    np.max(th,axis=(1,2),where=valid,initial=-np.inf)
                    -np.min(th,axis=(1,2),where=valid,initial=np.inf),0)
    # sector bins are centred on FROM bearings, with north crossing zero
    pixel_sector = ((th+22.5)%360//45).astype(int)
    wind = wind_to_angle(x)
    from_angle = (np.rad2deg(wind)+180)%360
    tile_sector = ((from_angle+22.5)%360//45).astype(int)
    pixel_counts = np.bincount(pixel_sector[valid],minlength=8)
    tile_counts = np.bincount(tile_sector[has_wind],minlength=8)
    report = dict(n_tiles=len(x),n_windy_tiles=int(has_wind.sum()),
                  northerly_tiles=int(has_north.sum()),wrap_streak_tiles=int(streak.sum()),
                  range_gt300_tiles=int((span > 300).sum()),
                  wrap_streak_and_range_gt300_tiles=int((streak & (span > 300)).sum()),
                  northerly_pixels=int(north.sum()),opposite_pixels=int(opposite.sum()),
                  sector_pixel_counts=dict(zip(SECTORS,map(int,pixel_counts))),
                  sector_tile_counts=dict(zip(SECTORS,map(int,tile_counts))),
                  downwind_by_from_sector=None)
    if y is not None:
        growth,_ = growth_angles(x,y)
        theta = np.deg2rad(th.astype(np.float64)+180)
        speed = x[:,8].astype(np.float64)
        u = np.sum(speed*np.sin(theta),axis=(1,2))
        v = np.sum(speed*np.cos(theta),axis=(1,2))
        mass = speed.sum(axis=(1,2))
        eligible = np.isfinite(growth) & has_wind & (np.hypot(u,v) > 1e-8*mass)
        downwind = np.abs(wrap(growth-wind)) < np.pi/2
        counts = np.bincount(tile_sector[eligible],minlength=8)
        successes = np.bincount(tile_sector[eligible & downwind],minlength=8)
        report['downwind_by_from_sector'] = {
            name:dict(n=int(n),n_downwind=int(k),downwind_fraction=float(k/n) if n else None)
            for name,n,k in zip(SECTORS,counts,successes)}
        report['n_growth_excluded'] = int((~eligible).sum())
    else:
        report['reason'] = 'test labels sealed; input-only audit'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(os.environ.get('NDWS_ROOT','.')))
    parser.add_argument('--out',type=Path,default=Path('reports/audit'))
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    result = dict(audit='A8',exploratory=True,frame='row0=north (D-015)',
                  definitions=dict(northerly='any positive-speed pixel FROM within 30 degrees of N',
                                   wrap_streak='northerly pixel AND FROM pixel in [120,240] degrees',
                                   range_gt300='max(th)-min(th)>300 over positive-speed pixels',
                                   sectors='eight 45-degree FROM sectors centred on N,NE,E,SE,S,SW,W,NW',
                                   tile_direction='speed-weighted circular FROM mean',
                                   downwind='growth within 90 degrees of TO; >=5 new pixels, >=1px displacement'),
                  limit=args.limit,splits={})
    for split in ('train','val','test'):
        x = load_inputs(split,args.limit,args.root)
        y = None
        if split != 'test':
            with np.load(args.root/'data'/f'ndws_{split}.npz') as data:
                y = data['y'][:args.limit]
        result['splits'][split] = audit(x,y)
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/'A8_wrap.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,allow_nan=False))


if __name__ == '__main__':
    main()
