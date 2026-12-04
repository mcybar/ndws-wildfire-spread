"""milestone fig 2: (left) val fire frequency per pixel, (right) val AP of R5/R6/R7/R7b, full labels vs centre 5x5
masked in train+val (center-masked training runs in climb/rotmask). val only.
usage: python -m analysis.fig_artefact <out.pdf>
"""

def main():
    import sys, json, glob
    from pathlib import Path
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ROOT = Path(__file__).resolve().parents[1]
    plt.rcParams.update(
        {
            'font.size': 8,
            'axes.titlesize': 8,
            'axes.labelsize': 8,
            'legend.fontsize': 7,
            'xtick.labelsize': 7,
            'ytick.labelsize': 7,
        }
    )

    y = np.load(ROOT/'data/ndws_val.npz')['y']
    obs = (y>=0).sum(0)
    freq = np.where(obs>0,(y==1).sum(0)/np.maximum(obs,1),0)

    def aps(pat):
        return [json.load(open(f))['val']['ap_pooled'] for f in sorted(glob.glob(str(ROOT/pat)))]

    rows = ['R5','R6','R7','R7b']
    full = [aps(f'runs/{r}/s*/metrics.json') for r in rows]
    masked = [aps(f'climb/rotmask/{r}m/s*/metrics.json') for r in rows]

    fig, (a0,a1) = plt.subplots(1,2,figsize=(6.9,2.0),gridspec_kw={'width_ratios':[1,2.1]})
    im = a0.imshow(freq,cmap='inferno',vmin=0,vmax=0.86)
    a0.set_title('val: P(fire next day) per pixel')
    a0.set_xlabel('column'); a0.set_ylabel('row (0 = north)')
    cb = fig.colorbar(im,ax=a0,fraction=0.046,pad=0.04); cb.ax.tick_params(labelsize=6)
    a0.annotate(
        '(32,31): 0.85',
        xy=(31, 32),
        xytext=(4, 54),
        color='w',
        fontsize=7,
        arrowprops=dict(arrowstyle='->', color='w', lw=0.7),
    )

    x = np.arange(len(rows)); w=0.36
    for k,(vals,lab,c) in enumerate([(full,'full labels','C0'),(masked,'centre 5x5 masked (train+val)','C1')]):
        xs = x+(k-0.5)*w
        m = [np.mean(v) if v else np.nan for v in vals]
        a1.bar(xs,m,w,color=c,alpha=0.55,label=lab)
        for xi,v in zip(xs,vals):
            a1.scatter(np.full(len(v),xi),v,s=6,color=c,zorder=3)
        for xi,mi in zip(xs,m):
            if not np.isnan(mi): a1.text(xi+0.19,mi+0.002,f'{mi:.3f}',ha='left',fontsize=6)
    a1.set_xticks(x); a1.set_xticklabels(['R5 no rot.','R6 random rot.','R7 wind-aligned','R7b placebo'])
    a1.set_ylim(0.19,0.325); a1.set_ylabel('val AP (best epoch)')
    a1.legend(loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,frameon=False)
    a1.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'reports/figures/fig_artefact.pdf')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
