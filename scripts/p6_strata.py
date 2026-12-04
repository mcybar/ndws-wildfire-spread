"""where the model is good or weak: val_confirm metrics inside train-tercile strata of six tile covariates"""
from src.provenance import command
import argparse, json, sys
from pathlib import Path
import numpy as np
from src import p6 as P6, spread as S
from src.data import tile_speed
from src.utils import git_sha

ROOT = P6.ROOT
UNIT = dict(
    wind='m/s', erc='index', pdsi='index', slope='m per km', fire_size='burning px', population='people per km2'
)
PAIRS = (('R7','R6'), ('R7','R7b'), ('R5s','R5'))


def covariates(x):
    # float32 copies of the float16 rasters (STEER B-1)
    f = lambda c: x[:,c].astype(np.float32)
    return dict(wind=tile_speed(x), erc=f(9).mean((1,2)), pdsi=f(1).mean((1,2)),
                slope=np.hypot(*np.gradient(f(0), axis=(-2,-1))).mean((1,2)),
                fire_size=(x[:,11] == 1).sum((1,2)).astype(np.float32), population=f(10).mean((1,2)))


def seeds(row):
    return sorted(p.name for p in (ROOT/'runs'/row).glob('s*') if (p/'probs_val.npy').exists())


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out', default=str(ROOT/'reports/p6/strata'))
    a.add_argument('--figs', default=str(ROOT/'reports/p6/figs'))
    a.add_argument('--B', type=int, default=2000)
    a.add_argument('--models', default='R5,B_downwind_upslope')
    a = a.parse_args()
    models = a.models.split(',')

    with np.load(ROOT/'data/ndws_train.npz') as z: xt, yt = z['x'], z['y']
    ctr = covariates(xt)
    with np.load(ROOT/'data/ndws_val.npz') as z: x, y = z['x'], z['y']
    cva = covariates(x)
    halves = json.load(open(ROOT/'data/splits/val_halves.json'))
    Sx, C = np.array(halves['val_search']), np.array(halves['val_confirm'])
    groups = np.array(json.load(open(ROOT/'data/splits/groups_val.json')))
    prev = x[:,11]; geo = S.geometry(prev)
    t = S.target(y, prev, geo, km=5, mask_centre=True)
    sub = lambda idx: {k: v[idx] for k, v in geo.items()}
    maps, geo_t = {}, None
    for m in models:
        if m.startswith('B_'):
            if geo_t is None: geo_t = S.geometry(xt[:,11])
            terrain = m == 'B_downwind_upslope'
            maps[m] = S.predict_rule(S.fit_rule(xt, yt, geo_t, terrain), x, geo, terrain)
        else:
            maps[m] = P6.ens(m, 'val')
    del xt, yt, geo_t

    cov_doc, bins = {}, {}
    for c in ctr:
        edges = np.unique(np.quantile(ctr[c], [1/3, 2/3]))
        b = np.digitize(cva[c], edges); bins[c] = b
        nb = len(edges)+1
        cov_doc[c] = dict(
            unit=UNIT[c],
            edges=edges.tolist(),
            train_counts=np.bincount(np.digitize(ctr[c], edges), minlength=nb).tolist(),
            confirm_counts=np.bincount(b[C], minlength=nb).tolist(),
        )

    def metrics(p, idx, thr):
        e = S.evaluate(p[idx], y[idx], prev[idx], sub(idx), thr=thr, km=5, mask_centre=True)
        e['n_cand'], e['n_pos'] = int((t[idx] != -1).sum()), int((t[idx] == 1).sum())
        return e

    overall, rows = {}, {}
    for m, p in maps.items():
        thr = S.f1_threshold(p[Sx], t[Sx])
        overall[m] = metrics(p, C, thr)
        rows[m] = {}
        for c in ctr:
            rows[m][c] = []
            for k in range(len(cov_doc[c]['edges'])+1):
                idx = C[bins[c][C] == k]
                e = metrics(p, idx, thr)
                ci = P6.boot_ap(p[idx], t[idx], groups[idx], B=a.B)
                rows[m][c].append(
                    dict(
                        bin=k,
                        n_tiles=len(idx),
                        n_cand=e['n_cand'],
                        n_pos=e['n_pos'],
                        base_rate=e['base_rate'],
                        band_ap=e['band_ap'],
                        ap_lo=ci['lo'],
                        ap_hi=ci['hi'],
                        lift=e['band_ap'] / e['base_rate'],
                        recall_top20=e['recall_top20'],
                        prec_at_r80=e['prec_at_r80'],
                        f1=e['f1'],
                        thr=thr,
                        dir_within45=e['dir_within45'],
                        dir_n=e['dir_n'],
                        top1=e['top1'],
                        n_grow=e['n_tiles'],
                    )
                )
        print(m, 'overall band_ap', round(overall[m]['band_ap'], 4), flush=True)

    # Ensemble-minus-rule in every bin, seed-paired wind-alignment rows in every wind bin.
    con = {}
    seedmaps = {
        r: [np.load(ROOT / 'runs' / r / s / 'probs_val.npy').astype(np.float32) for s in seeds(r)]
        for r in ('R5', 'R5s', 'R6', 'R7', 'R7b')
    }
    common = {pr: sorted(set(seeds(pr[0])) & set(seeds(pr[1]))) for pr in PAIRS}
    for c in ctr:
        for k in range(len(cov_doc[c]['edges'])+1):
            idx = C[bins[c][C] == k]
            todo = [('R5-B_downwind_upslope', [maps['R5'][idx]], [maps['B_downwind_upslope'][idx]])]
            if c == 'wind':
                for A, Bn in PAIRS:
                    sa, sb = seeds(A), seeds(Bn)
                    todo.append(
                        (
                            f'{A}-{Bn}',
                            [seedmaps[A][sa.index(s)][idx] for s in common[A, Bn]],
                            [seedmaps[Bn][sb.index(s)][idx] for s in common[A, Bn]],
                        )
                    )
            for key, pa, pb in todo:
                r = P6.boot_delta(pa, pb, t[idx], groups[idx], B=a.B)
                con[f'{c}:{k}:{key}'] = dict(
                    delta=float(r['delta']),
                    lo=float(r['lo']),
                    hi=float(r['hi']),
                    p=float(r['p']),
                    per_seed=[float(v) for v in r['per_seed']],
                    n_tiles=len(idx),
                )

    meta = dict(
        git_sha=git_sha(),
        cmd=command(),
        B=a.B,
        seed=0,
        models=models,
        edges_from='train',
        split='val_confirm',
        variant='centre',
        thr_from='val_search',
        covariate_dtype='float32',
    )
    doc = dict(
        meta=meta,
        covariates=cov_doc,
        bin={c: bins[c].tolist() for c in bins},
        overall=overall,
        rows=rows,
        contrasts=con,
    )
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'strata.json').write_text(json.dumps(doc, indent=1))

    L = [
        '# Strata on val_confirm (band AP, centre variant; edges = train terciles)',
        '',
        f'Overall band AP: ' + ', '.join(f'{m} {overall[m]["band_ap"]:.4f}' for m in models),
        '',
        '| covariate | bin | range | tiles | base rate | '
        + ' | '.join(f'{m} lift [CI]' for m in models)
        + ' | dir_n |',
        '|---|---|---|---|---|' + '---|' * len(models) + '---|',
    ]
    for c in ctr:
        e = cov_doc[c]['edges']
        for k in range(len(e)+1):
            rng = f'< {e[0]:.3g}' if k == 0 else (f'>= {e[-1]:.3g}' if k == len(e) else f'{e[k-1]:.3g} to {e[k]:.3g}')
            r0 = rows[models[0]][c][k]
            cells = [
                f'{r["lift"]:.2f} [{r["ap_lo"]/r["base_rate"]:.2f}, {r["ap_hi"]/r["base_rate"]:.2f}]'
                for r in (rows[m][c][k] for m in models)
            ]
            L.append(
                f'| {c} ({cov_doc[c]["unit"]}) | {k} | {rng} | {r0["n_tiles"]} | {r0["base_rate"]:.4f} | '
                + ' | '.join(cells)
                + f' | {r0["dir_n"]} |'
            )
    L += ['', '| contrast | delta | 95% CI | p | tiles |', '|---|---|---|---|---|']
    L += [
        f'| {k} | {v["delta"]:+.4f} | [{v["lo"]:+.4f}, {v["hi"]:+.4f}] | {v["p"]:.3f} | {v["n_tiles"]} |'
        for k, v in con.items()
    ]
    (out/'strata.md').write_text('\n'.join(L)+'\n')

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, c in zip(axs.ravel(), ctr):
        nb = len(cov_doc[c]['edges'])+1
        for j, m in enumerate(models):
            r = rows[m][c]; xs = np.arange(nb)+(j-(len(models)-1)/2)*0.2
            lift = np.array([q['lift'] for q in r])
            lo = np.array([q['ap_lo']/q['base_rate'] for q in r]); hi = np.array([q['ap_hi']/q['base_rate'] for q in r])
            ax.errorbar(xs, lift, yerr=[lift-lo, hi-lift], fmt='o', ms=4, capsize=2, label=m)
        ax.set_xticks(range(nb)); ax.set_xticklabels(['low','mid','high'][:nb] if nb == 3 else ['low','high'])
        ax.set_title(f'{c} ({cov_doc[c]["unit"]})', fontsize=9); ax.grid(alpha=0.3)
    for ax in axs[:,0]: ax.set_ylabel('lift = band AP / base rate')
    axs[0,0].legend(fontsize=7)
    fig.suptitle('Band AP lift by train-tercile stratum, val_confirm (95% fire-cluster CI)', fontsize=10)
    fig.tight_layout()
    f = Path(a.figs); f.mkdir(parents=True, exist_ok=True)
    fig.savefig(f/'fig_strata.pdf'); fig.savefig(f/'fig_strata.png', dpi=150)


if __name__ == '__main__':
    main()
