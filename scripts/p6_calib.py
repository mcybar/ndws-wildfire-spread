"""can the ensemble probabilities be read as probabilities: temperature on val_search cells, ECE / Brier / NLL and
reliability on val_confirm"""
from src.provenance import command
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from src import p6 as P6, spread as S
from src import metrics as M
from src.utils import git_sha

ROOT = P6.ROOT


def scale(p, T):
    p = np.clip(p, 1e-6, 1-1e-6)
    return 1/(1+np.exp(-np.log(p/(1-p))/T))


def nll(p, y):
    p = np.clip(p, 1e-6, 1-1e-6)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))


def mass_bins(p, bins=15):
    return np.array_split(np.argsort(p, kind='stable'), bins)


def stats(p, y):
    ece_mass = sum(abs((p[i]-y[i]).sum()) for i in mass_bins(p))/len(p)
    return dict(
        ece15=M.ece(p, y, bins=15),
        ece15_mass=float(ece_mass),
        brier=M.brier(p, y),
        nll=nll(p, y),
        band_ap=M.ap_pooled(p, y),
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out', default=str(ROOT/'reports/p6/calib'))
    a.add_argument('--figs', default=str(ROOT/'reports/p6/figs'))
    a.add_argument('--models', default='R5,cr25_A')
    a = a.parse_args()
    models = a.models.split(',')

    with np.load(ROOT/'data/ndws_val.npz') as z: x, y = z['x'], z['y']
    halves = json.load(open(ROOT/'data/splits/val_halves.json'))
    Sx, C = np.array(halves['val_search']), np.array(halves['val_confirm'])
    prev = x[:,11]
    t64 = S.target(y, prev, S.geometry(prev), km=5, mask_centre=True)
    off = P6.windows(len(y))
    prevw = P6.cut(x, off)[:,11]
    t48 = S.target(P6.window_labels(y, off), prevw, S.geometry(prevw), km=5)

    rows = {}
    for m in models:
        frame = 'W48' if m.startswith('cr25_A') else 'F64'
        p, t = P6.ens(m, 'val'), (t48 if frame == 'W48' else t64)
        cells = lambda idx: (p[idx][t[idx] != -1].astype(np.float64), t[idx][t[idx] != -1].astype(np.float64))
        ps, ys = cells(Sx)   # the fit sees val_search cells only
        T = float(
            np.exp(
                minimize_scalar(
                    lambda v: nll(scale(ps, np.exp(v)), ys), bounds=(-3, 3), method='bounded', options=dict(xatol=1e-8)
                ).x
            )
        )
        pc, yc = cells(C)
        rel = {}
        for when, q in (('before', pc), ('after', scale(pc, T))):
            rel[when] = [dict(mean_p=float(q[i].mean()), frac_pos=float(yc[i].mean()), n=len(i)) for i in mass_bins(q)]
        rows[m] = dict(frame=frame, T=T, search=dict(nll_before=nll(ps, ys), nll_after=nll(scale(ps, T), ys)),
                       confirm=dict(before=stats(pc, yc), after=stats(scale(pc, T), yc)), reliability=rel)
        print(m, frame, 'T', round(T, 4), 'band_ap', round(rows[m]['confirm']['before']['band_ap'], 4), flush=True)

    meta = dict(
        git_sha=git_sha(),
        cmd=command(),
        models=models,
        fit='val_search',
        report='val_confirm',
        variant='centre',
        cells='target cells t != -1',
        bins=15,
    )
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'calibration.json').write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))

    L = [
        '# Calibration on val_confirm target cells (temperature fit on val_search)',
        '',
        '| model | frame | T | when | ECE (width) | ECE (mass) | Brier | NLL | band AP |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for m, r in rows.items():
        for when in ('before', 'after'):
            c = r['confirm'][when]
            L.append(
                f'| {m} | {r["frame"]} | {r["T"]:.3f} | {when} | {c["ece15"]:.4f} | {c["ece15_mass"]:.4f} |'
                f' {c["brier"]:.4f} | {c["nll"]:.4f} | {c["band_ap"]:.4f} |'
            )
    (out/'calibration.md').write_text('\n'.join(L)+'\n')

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, when in zip(axs, ('before', 'after')):
        lo = 1
        for m, r in rows.items():
            b = r['reliability'][when]
            mp, fp = np.array([q['mean_p'] for q in b]), np.array([q['frac_pos'] for q in b])
            ax.plot(mp, np.maximum(fp, 1e-4), 'o-', ms=3, label=f'{m} (T={r["T"]:.2f})' if when == 'after' else m)
            lo = min(lo, mp.min(), fp[fp > 0].min())
        lo = max(lo/2, 1e-4)
        ax.plot([lo, 1], [lo, 1], 'k--', lw=0.8)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
        ax.set_xlabel('mean predicted probability')
        ax.set_title(f'{when} temperature scaling', fontsize=10)
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=7)
    axs[0].set_ylabel('observed fraction advancing')
    fig.suptitle('Reliability on val_confirm band cells, 15 equal-mass bins', fontsize=10)
    fig.tight_layout()
    f = Path(a.figs); f.mkdir(parents=True, exist_ok=True)
    fig.savefig(f/'fig_reliability.pdf'); fig.savefig(f/'fig_reliability.png', dpi=150)


if __name__ == '__main__':
    main()
