"""Sector-head comparison: arm A (crop ctl) vs D (crop + sector head), val_confirm on the fixed 48x48 windows.
band AP, map direction/sector metrics, head sector top-1, McNemar on ensemble top-1 (D head vs A map).
reference row: sp2_bandhv (full-tile trained) maps cut to the same windows."""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np
    from scipy.stats import binomtest
    ROOT = Path(__file__).resolve().parents[1]
    from src import spread as SP
    from src.metrics import ap_pooled

    R = ROOT/'climb/runs'
    seeds = range(1,9)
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
    # per-tile truth for the sector reads (same definition as SP.sector_scores)
    sc = SP.sectors(np.zeros_like(t,dtype=np.float32)[C],t[C],geoC,1.)
    g = SP.growing(t[C]); tn = sc['true_n'][g]; best = tn == tn.max(1,keepdims=True)


    def score(p, head=None):
        thr = SP.f1_threshold(p[S],t[S])
        e = SP.evaluate(p[C],yw[C],prev[C],geoC,thr=thr)
        pn = SP.sectors(p[C],t[C],geoC,thr)['pred_n'][g]+np.random.default_rng(0).random(tn.shape)*1e-12
        out = dict(band=e['band_ap'],dir45=e['dir_within45'],map_top1=e['top1'],rec20=e['recall_top20'],
                   map_ok=best[np.arange(len(best)),pn.argmax(1)])
        if head is not None:
            out['head_ok'] = best[np.arange(len(best)),head[C][g].argmax(1)]
            out['head_top1'] = float(out['head_ok'].mean())
        return out


    load = lambda name, f='probs_val.npy': np.load(R/name/f).astype(np.float32)
    res, ens = {}, {}
    for arm in ('A','D'):
        names = [f'cr_{arm}_s{s}' for s in seeds if (R/f'cr_{arm}_s{s}/metrics.json').exists()]
        P = [load(nm) for nm in names]
        H = [load(nm,'probs_sec_val.npy') for nm in names] if arm == 'D' else [None]*len(P)
        per = [score(p,hd) for p, hd in zip(P,H)]
        ens[arm] = score(np.mean(P,0),np.mean(H,0) if arm == 'D' else None)
        res[arm] = dict(
            n=len(names),
            **{k: float(np.mean([q[k] for q in per])) for k in per[0] if not k.endswith('_ok')},
            per_seed_band=[round(q['band'], 4) for q in per],
            **{f'ens_{k}': v for k, v in ens[arm].items() if not k.endswith('_ok')},
        )
    ref = [np.load(R/f'sp2_bandhv_s{s}/probs_val.npy').astype(np.float32)[n,rows,cols] for s in (1,2,3)]
    res['ref_bandhv_full_tile_cut'] = {k: v for k, v in score(np.mean(ref,0)).items() if not k.endswith('_ok')}
    a, d = ens['A']['map_ok'], ens['D']['head_ok']
    b_, c_ = int((d & ~a).sum()), int((a & ~d).sum())
    res['mcnemar_Dhead_vs_Amap'] = dict(D_only=b_,A_only=c_,p=binomtest(b_,b_+c_).pvalue if b_+c_ else 1.)
    res['rule'] = dict(top1_gain=ens['D']['head_top1']-ens['A']['map_top1'],band_diff=res['D']['band']-res['A']['band'])
    res['rule']['adopt'] = bool(
        res['rule']['top1_gain'] >= 0.03
        and res['mcnemar_Dhead_vs_Amap']['p'] < 0.05
        and res['rule']['band_diff'] >= -0.004
    )
    res['chance_top1'] = float((best.sum(1)/8).mean()); res['n_growing'] = int(g.sum())
    print(json.dumps(res,indent=1))
    json.dump(res,open(ROOT/'analysis/sector_read.json','w'),indent=1)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
