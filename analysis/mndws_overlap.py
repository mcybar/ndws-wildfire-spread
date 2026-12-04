"""leak audit for mNDWS (north-up, 1 km, 32x32; analysis/convert_mndws.py) against NDWS val+test inputs. no labels read
except the NDWS val/test PrevFireMask, which is an input.
mNDWS is a separate 500 m export, so exact block hashing (analysis/dedup.py) can't work. elevation is compared at 2 km:
each mNDWS tile -> 4 phase-shifted 2 km grids -> central 8x8 template (16 km), SSD against every 8x8 window of every
2 km NDWS tile (conv2d). a location match = RMSE/template std < 0.2 (null with the rows mis-oriented: 1st pct 0.25).
same location alone is not a leak (NDWS train already shares 75% of val locations); the same FIRE is. mNDWS has no
dates, so a tile is dropped if any location-matched NDWS val/test tile has today's fire within 2 km of the mNDWS fire
(prev or next-day) after alignment, i.e. the same fire on some day. flat templates (std < 15 m) can't be located
and are dropped too.
usage: python analysis/mndws_overlap <mndws npz>  -> <npz>_keep.npy + _audit.json"""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np, torch, torch.nn.functional as F
    from scipy.ndimage import binary_dilation
    ROOT = Path(__file__).resolve().parents[1]
    d = 'mps' if torch.backends.mps.is_available() else 'cpu'
    THR, FLAT = 0.2, 15.

    src = sys.argv[1]
    nd = [np.load(ROOT/f'data/ndws_{s}.npz')['x'] for s in ('val','test')]
    ref_e = np.concatenate([a[:,0] for a in nd]).astype(np.float32)
    ref_f = np.concatenate([a[:,11] for a in nd]) == 1                         # NDWS val/test fire today (input)
    R = F.avg_pool2d(torch.as_tensor(ref_e)[:,None],2).to(d)                     # (N,1,32,32) @ 2 km
    R2 = F.avg_pool2d(R**2,8,1)*64
    z = np.load(src); q = z['x'][:,0].astype(np.float32)
    qf = (z['x'][:,11] == 1) | (z['y'] == 1)                                     # mNDWS fire, either day
    PH = [(a,b) for a in (0,1) for b in (0,1)]


    def match(e):
        # per mNDWS tile: (ratio, ndws idx, phase, 2 km pos) of every NDWS tile within THR, plus best ratio overall
        T = torch.stack([F.avg_pool2d(torch.as_tensor(e[:,a:a+30,b:b+30])[:,None],2)[:,:,3:11,3:11] for a, b in PH],1)
        tstd = T[:,0].flatten(1).std(1).numpy()
        best = np.full(len(e),np.inf,np.float32); cand = [[] for _ in range(len(e))]
        for s in range(0,len(e),8):
            t = T[s:s+8].reshape(-1,1,8,8).to(d)
            ssd = (R2-2*F.conv2d(R,t)+(t**2).sum((1,2,3))[None,:,None,None]).clamp(min=0)   # (N,8*4,25,25)
            ssd = ssd.reshape(len(R),-1,4*625)
            v, i = ssd.min(2)                                                    # best phase+pos per (ndws, template)
            ratio = ((v/64).sqrt().cpu().numpy()/np.maximum(tstd[s:s+8],1)[None])
            ii = i.cpu().numpy()
            best[s:s+8] = ratio.min(0)
            for n, k in zip(*np.nonzero(ratio < THR)):
                cand[s+k].append((float(ratio[n,k]),int(n),PH[ii[n,k]//625],divmod(int(ii[n,k]%625),25)))
        return best, cand, tstd


    best, cand, tstd = match(q)
    best_wrong, _, _ = match(q[:,::-1].copy())                                    # orientation null
    same_fire = np.zeros(len(q),bool)
    for k, cs in enumerate(cand):
        fk = binary_dilation(qf[k],iterations=2)
        for _, n, (a,b), (pr,pc) in cs:
            dr, dc = 2*pr-a-6, 2*pc-b-6                                          # mNDWS (r,c) -> NDWS (r+dr, c+dc)
            r0, c0 = max(0,-dr), max(0,-dc); r1, c1 = min(32,64-dr), min(32,64-dc)
            if r1 <= r0 or c1 <= c0: continue
            if (fk[r0:r1,c0:c1] & ref_f[n,r0+dr:r1+dr,c0+dc:c1+dc]).any():
                same_fire[k] = True; break
    flat = tstd < FLAT
    loc = np.array([len(c) > 0 for c in cand])
    keep = ~same_fire & ~flat
    np.save(src.replace('.npz','_keep.npy'),keep)
    audit = dict(
        n=len(q),
        location_match_valtest=int(loc.sum()),
        same_fire_dropped=int(same_fire.sum()),
        flat_dropped=int(flat.sum()),
        kept=int(keep.sum()),
        median_ratio_north_up=float(np.median(best)),
        median_ratio_flipped=float(np.median(best_wrong)),
        null_flipped_below_thr=float((best_wrong < THR).mean()),
    )
    json.dump(audit,open(src.replace('.npz','_audit.json'),'w'),indent=1)
    print(json.dumps(audit))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
