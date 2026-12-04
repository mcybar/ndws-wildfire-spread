"""pre-flight for centre-bias study: is there a centre leak beyond the masked 5x5?
band cells (centre-masked target), same distance + same local fire-count tercile:
new-fire rate within 8 px of (32,31) vs >= 16 px away. ratio > 1.5 -> score on random-offset crops."""

def main():
    import sys, json
    import numpy as np
    from scipy.ndimage import convolve
    from src import spread as SP

    rr,cc = np.indices((64,64)); rc = np.hypot(rr-32,cc-31)
    k = (np.add.outer(np.arange(-5,6)**2,np.arange(-5,6)**2) <= 25).astype(np.float32)[None]
    res = {}
    for split in ('train','val'):
        d = np.load(f'data/ndws_{split}.npz'); prev = d['x'][:,11]; y = d['y']
        geo = SP.geometry(prev); t = SP.target(y,prev,geo,km=5,mask_centre=True)
        m5 = convolve((prev == 1).astype(np.float32),k,mode='constant')
        dist = np.round(geo['dist']); L = t != -1
        out = {}
        for dsel in ([1],[1,2,3,4,5]):
            s = L & np.isin(dist,dsel)
            q = np.quantile(m5[s],[1/3,2/3]); terc = np.digitize(m5,q)
            rows = []
            for tq in range(3):
                near = s & (terc == tq) & (rc[None] <= 8); far = s & (terc == tq) & (rc[None] >= 16)
                pn, pf = (t[near] == 1).mean(), (t[far] == 1).mean()
                rows.append(dict(near=round(float(pn),3), far=round(float(pf),3), ratio=round(float(pn/pf),2),
                                 n_near=int(near.sum()), n_far=int(far.sum())))
            out[f'd in {dsel}'] = rows
        # radial profile of band rate (all distances), to see where the bump ends
        out['rate by radius from centre'] = {
            f'{a}-{b}': round(float((t[L & (rc[None] >= a) & (rc[None] < b)] == 1).mean()), 3)
            for a, b in ((3, 5), (5, 8), (8, 12), (12, 16), (16, 24), (24, 46))
        }
        res[split] = out; print(split,json.dumps(out,indent=1),flush=True)
    json.dump(res,open('analysis/centre_bias_check.json','w'),indent=1)


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
