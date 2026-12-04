"""crop-trained A at 25 ep (cr25_A s1-5) vs 15 ep (cr_A s1-8) vs final bandhv (s1-5, full tile cut to the windows).
val_confirm, fixed 48x48 windows, band AP + direction/sector/recall, single seeds and ensembles."""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np
    ROOT = Path(__file__).resolve().parents[1]
    from src import spread as SP
    from src.metrics import ap_pooled

    R = ROOT/'climb/runs'
    z = np.load(ROOT/'data/ndws_val.npz'); x, y = z['x'], z['y']
    off = np.load(R/'cr_A_s1/crop_off.npy'); c = 48
    r = np.arange(c); n = np.arange(len(y))[:,None,None]
    rows, cols = off[:,0,None,None]+r[:,None], off[:,1,None,None]+r[None]
    yc = y.copy(); yc[:,30:35,29:34] = -1
    yw, prev = yc[n,rows,cols], x[:,11][n,rows,cols]
    geo = SP.geometry(prev)
    t = SP.target(yw,prev,geo,km=5)
    h = json.load(open(ROOT / 'data/splits/val_halves.json'))
    S, C = np.array(h['val_search']), np.array(h['val_confirm'])
    geoC = {k: v[C] for k, v in geo.items()}


    def ev(p):
        e = SP.evaluate(p[C],yw[C],prev[C],geoC,thr=SP.f1_threshold(p[S],t[S]))
        return {k: round(e[k],4) for k in ('band_ap','dir_within45','top1','recall_top20','f1')}


    res = {}
    for tag, names, cut in (('cr25_A',[f'cr25_A_s{s}' for s in range(1,6)],False),
                            ('cr_A_15ep',[f'cr_A_s{s}' for s in range(1,9)],False),
                            ('bandhv_final',[f'sp2_bandhv_s{s}' for s in range(1,6)],True)):
        names = [nm for nm in names if (R/nm/'metrics.json').exists()]
        P = [np.load(R/nm/'probs_val.npy').astype(np.float32) for nm in names]
        if cut: P = [p[n,rows,cols] for p in P]
        single = [ap_pooled(p[C],t[C]) for p in P]
        res[tag] = dict(
            n=len(P),
            single=[round(v, 4) for v in single],
            single_mean=round(float(np.mean(single)), 4),
            single_sd=round(float(np.std(single, ddof=1)), 4),
            best_ep=[json.load(open(R / nm / 'metrics.json'))['best_ep'] for nm in names],
            ens=ev(np.mean(P, 0)),
        )
        print(tag,json.dumps(res[tag]),flush=True)
    json.dump(res,open(ROOT/'analysis/crop25_read.json','w'),indent=1)

    return locals()


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
