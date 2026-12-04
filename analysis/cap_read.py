"""Recompute the paper capacity/normalization sweep from three paired seeds.
Run with python -m analysis.cap_read; writes analysis/cap_read.json.
"""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np
    ROOT = Path(__file__).resolve().parents[1]
    from src import spread as S
    from src.metrics import ap_pooled

    prefix = 'cap'
    arms = ['ctl', 'w16', 'w48', 'w64', 'd3', 'd5', 'd6', 'nonorm', 'gn', 'ln']
    seeds = [1, 2, 3]
    z = np.load(ROOT/'data/ndws_val.npz'); x, y = z['x'], z['y']; prev = x[:, 11]
    geo = S.geometry(prev)
    t = S.target(y, prev, geo, mask_centre=True)
    h = json.load(open(ROOT / 'data/splits/val_halves.json'))
    Sx, C = np.array(h['val_search']), np.array(h['val_confirm'])
    geoC = {k: v[C] for k, v in geo.items()}


    def load(arm, s, f='probs_val.npy'):
        p = ROOT/f'climb/runs/{prefix}_{'ref' if arm == 'ctl' else arm}_s{s}'/f
        return np.load(p).astype(np.float32) if p.exists() else None


    tab = {}
    for arm in arms:
        rows = {}
        for s in seeds:
            p = load(arm, s)
            if p is None: continue
            r = dict(confirm=ap_pooled(p[C], t[C]), search=ap_pooled(p[Sx], t[Sx]))
            b, n = load(arm, s, 'probs_val_best.npy'), load(arm, s, 'probs_val_notta.npy')
            if b is not None: r['topk_gain_confirm'] = r['confirm']-ap_pooled(b[C], t[C])
            if n is not None: r['tta_gain_search'] = r['search']-ap_pooled(n[Sx], t[Sx])
            m = json.load(open(ROOT/f'climb/runs/{prefix}_{'ref' if arm == 'ctl' else arm}_s{s}/metrics.json'))
            r['best_ep'] = m['best_ep']
            thr = S.f1_threshold(p[Sx], t[Sx])
            e = S.evaluate(p[C], y[C], prev[C], geoC, mask_centre=True, thr=thr)
            r.update({k: e[k] for k in ('recall_top20', 'dir_within45', 'top1')})
            rows[s] = r
        tab[arm] = rows
        v = lambda k: np.mean([r[k] for r in rows.values() if k in r]) if rows else float('nan')
        print(
            f"{arm:8s} n={len(rows)} confirm {v('confirm'):.4f} search {v('search'):.4f} topk+"
            f" {v('topk_gain_confirm'):+.4f} tta+ {v('tta_gain_search'):+.4f} rec20 {v('recall_top20'):.3f} dir45"
            f" {v('dir_within45'):.3f} top1 {v('top1'):.3f} ep {[r['best_ep'] for r in rows.values()]}"
        )
    ctl = tab.get('ctl', {})
    for arm in arms:
        if arm == 'ctl': continue
        common = sorted(set(ctl) & set(tab[arm]))
        d = [tab[arm][s]['confirm']-ctl[s]['confirm'] for s in common]
        g = [(tab[arm][s]['recall_top20']-ctl[s]['recall_top20'], tab[arm][s]['top1']-ctl[s]['top1']) for s in common]
        print(f"{arm} - ctl: per-seed {np.round(d, 4).tolist()} mean {np.mean(d) if d else float('nan'):+.4f} "
              f"pos {sum(v > 0 for v in d)}/{len(d)} guard(rec20, top1) {np.round(g, 3).tolist()}")
    json.dump(tab, open(ROOT/'analysis/cap_read.json', 'w'), indent=1)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main()
