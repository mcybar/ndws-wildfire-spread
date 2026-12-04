"""flag tiles that spatially overlap a reference tile set (exact 8x8 elevation blocks, >= 3 votes on one shift).
reference tiles are indexed at their 64 grid-aligned blocks; query tiles are hashed at every position.
usage: python analysis/dedup <external.npz with x (N,12,64,64)>  -> <name>_keep.npy (drops overlaps with NDWS val/test)
"""

import sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

W = np.random.default_rng(0).integers(1,2**62,size=64,dtype=np.int64)


def _hash(elev, step):
    e = np.round(np.asarray(elev,dtype=np.float32)).astype(np.int64)
    win = sliding_window_view(e,(8,8),axis=(1,2))[:,::step,::step]
    win = win.reshape(*win.shape[:3],64)
    return (win*W).sum(-1), win.std(-1) > 2      # int64 wraparound hash, nonflat mask


class Index:
    def __init__(self, elev):
        H, ok = _hash(elev,8)                    # (n,8,8) aligned blocks
        t, i, j = np.nonzero(ok)
        h = H[t,i,j]
        o = np.argsort(h)
        self.h, self.t, self.i, self.j = h[o], t[o], i[o]*8, j[o]*8

    def overlaps(self, elev, min_votes=3, chunk=256):
        n = len(elev)
        hit = np.zeros(n,bool)
        partner = [[] for _ in range(n)]
        for s in range(0,n,chunk):
            H, ok = _hash(elev[s:s+chunk],1)     # (m,57,57) every position
            a, r, c = np.nonzero(ok)
            h = H[a,r,c]
            lo = np.searchsorted(self.h,h,'left'); hi = np.searchsorted(self.h,h,'right')
            m = hi-lo
            if not m.any(): continue
            q = np.repeat(np.arange(len(h)),m)
            ref = np.concatenate([np.arange(l,u) for l, u in zip(lo[m > 0],hi[m > 0])])
            key = np.stack([a[q]+s, self.t[ref], r[q]-self.i[ref], c[q]-self.j[ref]],1)
            uk, cnt = np.unique(key,axis=0,return_counts=True)
            good = uk[cnt >= min_votes]
            hit[good[:,0]] = True
            for g in good: partner[g[0]].append(tuple(g[1:]))
        return hit, partner


if __name__ == '__main__':
    if '--help' in sys.argv or '-h' in sys.argv:
        import argparse
        argparse.ArgumentParser(description=__doc__).print_help()
        sys.exit(0)
    held = np.concatenate([np.load(f'data/ndws_{s}.npz')['x'][:,0] for s in ('val','test')])
    idx = Index(held)
    xc = np.load(sys.argv[1])['x'][:,0]
    hit, _ = idx.overlaps(xc)
    out = sys.argv[1].replace('.npz','_keep.npy')
    np.save(out,~hit)
    print(f'{hit.sum()}/{len(xc)} external tiles overlap NDWS val/test -> dropped; keep mask {out}')
