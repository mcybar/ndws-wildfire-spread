"""qualitative figure. tiles by a fixed rule, never by eye: val_confirm tiles with >= 20 positives in the
F64 centre target, ranked by per-tile AP of the R5 best-epoch ensemble (ties by tile index); the tiles at positions
floor(q*(n-1)) for q = 0.1, 0.5, 0.9, then the windiest eligible tile not yet taken."""
from src.provenance import command
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src import p6 as P6, spread as S
from src.data import tile_speed
from src.metrics import ap_pooled
from src.utils import git_sha
from scripts.p6_saliency import saliency

RULE = (
    'eligible = val_confirm tiles with >= 20 positives in the F64 centre target; per-tile AP of the R5 best-epoch'
    ' ensemble; sorted ascending, ties by tile index; positions floor(q*(n-1)) for q = 0.1, 0.5, 0.9 (p10, p50, p90);'
    ' then the eligible tile with the largest wind (src.data.tile_speed) not already taken (windy)'
)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out', default='reports/p6/saliency'); a.add_argument('--figs', default='reports/p6/figs')
    a.add_argument('--models', default='R5,cr25_A')
    a = a.parse_args()
    mb, mc = a.models.split(',')
    z = np.load(P6.ROOT/'data/ndws_val.npz'); x, y = z['x'], z['y']
    C = np.array(json.load(open(P6.ROOT/'data/splits/val_halves.json'))['val_confirm'])
    prev = x[:,11]; geo = S.geometry(prev)
    t = S.target(y,prev,geo,km=5,mask_centre=True)
    p, pc = P6.ens(mb,'val'), P6.ens(mc,'val')
    wind, n_new = tile_speed(x), (t == 1).sum((1,2))
    elig = np.sort(C[n_new[C] >= 20])
    ap = np.array([ap_pooled(p[i],t[i]) for i in elig])
    ranked = elig[np.lexsort((elig,ap))]
    picks = [int(ranked[int(np.floor(q*(len(ranked)-1)))]) for q in (0.1,0.5,0.9)]
    rest = np.array([i for i in elig if i not in picks])
    picks.append(int(rest[np.lexsort((rest,-wind[rest]))][0]))
    by = dict(zip(elig.tolist(),ap.tolist()))
    tiles = [
        dict(idx=i, role=r, tile_ap=by[i], n_new=int(n_new[i]), wind=float(wind[i]))
        for i, r in zip(picks, ('p10', 'p50', 'p90', 'windy'))
    ]
    meta = dict(git_sha=git_sha(), cmd=command(), split='val_confirm', models=[mb,mc], kind={mb:'best',mc:'top3'})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'qual_tiles.json').write_text(
        json.dumps(dict(meta=meta, rule=RULE, n_eligible=len(elig), tiles=tiles), indent=1)
    )
    print('eligible', len(elig), [(r['role'],r['idx'],round(r['tile_ap'],3)) for r in tiles], flush=True)

    sal = saliency(mb,x[picks],t[picks]).sum(1)
    off = P6.windows(len(x))
    # tile-mean wind TO-vector from th (degrees, FROM) and vs: u east, v north; image row 0 = north
    a_to = np.deg2rad(x[:,5].astype(np.float32)+180); vs = x[:,8].astype(np.float32)
    u, v = (vs*np.sin(a_to)).mean((1,2)), (vs*np.cos(a_to)).mean((1,2))
    plt.rcParams.update({'font.size': 7})
    fig, axes = plt.subplots(4, 5, figsize=(6.9, 5.8))
    titles = [
        "today's fire,\n5 km band, wind",
        'tomorrow:\nadvance',
        f'{mb}\nensemble',
        f'{mc}\nensemble (window)',
        f'{mb}\nsaliency',
    ]
    for k, (i, r) in enumerate(zip(picks,tiles)):
        a_ = axes[k]
        cand, fire = t[i] != -1, prev[i] == 1
        a_[0].imshow(fire, cmap='Reds', vmin=0, vmax=1.5)
        a_[0].contour(cand, levels=[0.5], colors='grey', linewidths=0.5)
        L = min(3*np.hypot(u[i],v[i]), 28)/max(np.hypot(u[i],v[i]), 1e-6)
        a_[0].arrow(32, 32, L*u[i], -L*v[i], color='tab:blue', width=0.8, head_width=4, length_includes_head=True)
        a_[1].imshow(np.where(cand, t[i], np.nan), cmap='Oranges', vmin=-0.3, vmax=1)
        # probabilities only on band cells: the loss never saw the rest of the tile
        w = np.full((64,64), np.nan); r0, c0 = off[i]; w[r0:r0+48,c0:c0+48] = pc[i]
        pb, wb = np.where(cand, p[i], np.nan), np.where(cand, w, np.nan)
        vm = np.nanmax(np.concatenate((pb.ravel(), wb.ravel())))   # one colour scale for both models
        a_[2].imshow(pb, cmap='viridis', vmin=0, vmax=vm)
        a_[3].imshow(wb, cmap='viridis', vmin=0, vmax=vm)
        a_[3].add_patch(Rectangle((c0-0.5,r0-0.5), 48, 48, fill=False, ec='k', lw=0.6))
        a_[4].imshow(sal[k], cmap='magma')
        for ax in a_[1:]:
            ax.contour(fire, levels=[0.5], colors='w' if ax is a_[4] else 'k', linewidths=0.4)
        for j, ax in enumerate(a_):
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0: ax.set_title(titles[j], fontsize=7)
        a_[0].set_ylabel(
            f"{r['role']}: tile {i}\nAP {r['tile_ap']:.2f}, {r['n_new']} new\nwind {r['wind']:.1f} m/s", fontsize=6
        )
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.3)
    Path(a.figs).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.figs)/'fig_qual.pdf')


if __name__ == '__main__':
    main()
