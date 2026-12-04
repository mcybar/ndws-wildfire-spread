"""Milestone figure: spread target and R5 (5-seed mean) on two val tiles picked by a fixed rule
(tiles with >= 20 new band cells whose direction error is closest to the 25th and 75th percentile)."""

def main():
    import sys
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src import spread as S

    from pathlib import Path
    out = sys.argv[1] if len(sys.argv) > 1 else 'reports/figures/fig_spread.pdf'
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    z = np.load('data/ndws_val.npz'); x, y = z['x'], z['y']
    prev = x[:, 11]
    geo = S.geometry(prev)
    t = S.target(y, prev, geo)
    p = np.mean([np.load(f'runs/R5/s{s}/probs_val.npy').astype(np.float32) for s in range(5)], 0)
    ang = S.direction(p, t, geo)
    big = np.isfinite(ang) & ((t == 1).sum((1, 2)) >= 20)
    idx = np.flatnonzero(big)
    picks = [idx[np.argmin(np.abs(ang[idx]-np.percentile(ang[idx], q)))] for q in (25, 75)]


    def vec(w, i):
        v = np.einsum('hw,chw->c', w, geo['u'][i])
        return v/np.linalg.norm(v)


    plt.rcParams.update({'font.size': 8})
    fig, axes = plt.subplots(1, 6, figsize=(6.9, 1.6))
    for j, i in enumerate(picks):
        cand = t[i] != -1
        a = axes[3*j:3*j+3]
        a[0].imshow(prev[i] == 1, cmap='Reds', vmin=0, vmax=1.5)
        a[0].contour(cand, levels=[0.5], colors='grey', linewidths=0.5)
        a[0].set_title('day 0 fire mask\n+ 5 km band', fontsize=7)
        truth = np.where(cand, t[i], np.nan)
        a[1].imshow(truth, cmap='Oranges', vmin=-0.3, vmax=1)
        a[1].contour(prev[i] == 1, levels=[0.5], colors='k', linewidths=0.5)
        a[1].set_title('tomorrow: advance', fontsize=7)
        a[2].imshow(np.where(cand, p[i], np.nan), cmap='viridis')
        a[2].contour(prev[i] == 1, levels=[0.5], colors='w', linewidths=0.5)
        a[2].set_title(f'predicted next day fire\nerror {ang[i]:.0f}°', fontsize=7)
        fire = np.argwhere(prev[i] == 1).mean(0)
        pc = np.where(cand, p[i], 0)
        wp = np.where(cand, pc-pc[cand].mean(), 0)
        rr, cc = np.nonzero(cand | (prev[i] == 1))
        half = max(np.ptp(rr), np.ptp(cc))/2+2
        mid = ((rr.min()+rr.max())/2, (cc.min()+cc.max())/2)
        for w, c, ax in (((t[i] == 1).astype(float), 'tab:orange', a[1]), (wp, 'r', a[2])):
            v = vec(w, i)*half*0.6
            ax.arrow(
                fire[1],
                fire[0],
                v[1],
                v[0],
                color=c,
                width=half * 0.04,
                head_width=half * 0.18,
                length_includes_head=True,
            )
        for ax in a:
            ax.set_xlim(mid[1]-half, mid[1]+half); ax.set_ylim(mid[0]+half, mid[0]-half)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(out)
    print('tiles', picks, 'errors', ang[picks].round(1))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
