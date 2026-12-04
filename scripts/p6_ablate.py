"""channel-group permutation ablation on val_confirm. a group's raw channels are swapped as whole
rasters between tiles, the same permuted input goes to the five best-epoch members, probabilities are
averaged and scored against the unpermuted target. R5 on F64 centre, cr25_A on its W48 windows."""
from src.provenance import command
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from src.train64 import build, predict, features, to_phys, get_device
from src import p6 as P6, spread as S
from src.utils import git_sha
from src.train import make_model
from src.evaluate import predict as old_predict

GROUPS = dict(fire=[11], terrain=[0], vegetation=[2], drought=[1,9], weather=[3,4,6,7], wind=[5,8], population=[10],
              covariates=list(range(11)))


def frame(name):
    return 'W48' if name.startswith('cr25') else 'F64'


def physical(x, old=False):
    q = to_phys(x)
    if old:
        a, sp = torch.deg2rad(x[:,5].float()+180), x[:,8].float()
        q = torch.cat((q[:,:9], (sp*a.sin())[:,None], (sp*a.cos())[:,None], q[:,11:]),1)
    return q


def old_features(q, cfg):
    # R5's identity Warp: normalized covariates, raw fire, valid mask, empty extra channel.
    z = torch.cat((features(q,'')[:,:11], q[:,11:12], torch.ones_like(q[:,11:12]), torch.zeros_like(q[:,11:12])),1)
    p = (cfg['canvas']-64)//2
    return torch.nn.functional.pad(z,(p,cfg['canvas']-64-p,p,cfg['canvas']-64-p))


def nets(name):
    # Best-epoch nets: R5 ckpt.pt/best_model, climb model.pt.
    d, out = get_device(), []
    for m in P6.FINAL[name]:
        info = json.load(open(P6.ROOT/m/'metrics.json'))
        if 'config' in info:
            cfg = info['config']
            net = make_model(cfg,info['seed']).to(d)
            net.load_state_dict(torch.load(P6.ROOT/m/'ckpt.pt',map_location='cpu',weights_only=False)['best_model'])
        else:
            cfg = info['cfg']
            net = build(cfg,features(to_phys(torch.zeros(2,12,64,64)),cfg['feats']).shape[1]).to(d)
            net.load_state_dict(torch.load(P6.ROOT/m/'model.pt',map_location=d))
        out.append((net.eval(),cfg))
    return out


def scene(fr, n=None):
    # val_confirm tiles (first n) in frame fr: idx, x, y, prev, geo, target kwargs
    z = np.load(P6.ROOT/'data/ndws_val.npz'); x, y = z['x'], z['y']
    C = np.array(json.load(open(P6.ROOT/'data/splits/val_halves.json'))['val_confirm'])[:n]
    if fr == 'W48':
        off = P6.windows(len(y))
        x, y, kw = (
            P6.cut(x[C], off[C]),
            P6.window_labels(y[C], off[C]),
            dict(km=5),
        )  # window labels carry the centre mask
    else:
        x, y, kw = x[C], y[C], dict(km=5,mask_centre=True)
    prev = x[:,11]
    return C, x, y, prev, S.geometry(prev), kw


def ens(models, x):
    X = torch.as_tensor(x).to(get_device())
    return np.mean([predict(m,X,cfg) if 'feats' in cfg else old_predict(m,x,cfg,get_device()) for m, cfg in models],0)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out', default='reports/p6/ablation'); a.add_argument('--figs', default='reports/p6/figs')
    a.add_argument('--reps', type=int, default=5); a.add_argument('--tiles', type=int)
    a.add_argument('--models', default='R5,cr25_A'); a.add_argument('--groups', default=','.join(GROUPS))
    a.add_argument('--replot', action='store_true', help='redraw the figure from <out>/ablation.json, no inference')
    a = a.parse_args()
    groups = {g: GROUPS[g] for g in a.groups.split(',')}
    if a.replot:
        d = json.load(open(Path(a.out)/'ablation.json'))
        return fig(d['rows'], d['meta']['groups'], a.figs)
    rows = {}
    for name in a.models.split(','):
        fr = frame(name)
        C, x, y, prev, geo, kw = scene(fr,a.tiles)
        def score(p):
            r = S.evaluate(p,y,prev,geo,thr=0.5,**kw)   # thr only feeds f1 / sectors, not reported here
            return dict(band_ap=r['band_ap'],dir_within45=r['dir_within45'],recall_top20=r['recall_top20'])
        models = nets(name)
        ref = score(ens(models,x))
        stored = P6.ens(name,'val','best')[C]
        stored_ap = S.band_ap(stored,S.target(y,prev,geo,**kw))
        assert abs(ref['band_ap']-stored_ap) <= 5e-4, (name, ref['band_ap'], stored_ap)
        res = {g: [] for g in groups}
        for r in range(a.reps):
            perm = np.random.default_rng(1000+r).permutation(len(x))
            for g, ch in groups.items():
                xp = x.copy(); xp[:,ch] = x[np.ix_(perm,ch)]
                res[g].append(score(ens(models,xp)))
                print(name, r, g, round(res[g][-1]['band_ap'],4), flush=True)
        out = {}
        for g, rs in res.items():
            ap = [s['band_ap'] for s in rs]
            out[g] = dict(band_ap=ap, delta_mean=float(np.mean(ap)-ref['band_ap']), delta_sd=float(np.std(ap)),
                          dir_within45_delta_mean=float(np.mean([s['dir_within45'] for s in rs])-ref['dir_within45']),
                          recall_top20_delta_mean=float(np.mean([s['recall_top20'] for s in rs])-ref['recall_top20']))
        rows[name] = dict(frame=fr, n_tiles=len(C), ref=ref, ref_stored_ap=stored_ap, groups=out)
        print(name, 'ref', round(ref['band_ap'],4), 'stored', round(stored_ap,4), flush=True)

    meta = dict(
        git_sha=git_sha(),
        cmd=command(),
        reps=a.reps,
        split='val_confirm',
        kind='best',
        groups=groups,
        tiles=a.tiles,
        device=str(get_device()),
        perm='np.random.default_rng(1000+rep).permutation(n_tiles), whole rasters',
    )
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'ablation.json').write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))

    names = list(rows)
    L = [
        '# Channel-group permutation ablation (val_confirm)',
        '',
        (
            'Five best-epoch seeds, probabilities averaged: R5 uses `ckpt.pt`/`best_model`, no flip TTA; cr25_A uses'
            f' `model.pt`, hv TTA (not top-3 maps). {a.reps} permutation reps, whole rasters swapped between tiles,'
            ' scored against the unpermuted target. Correlated channels share credit: permuting one group leaves its'
            ' information partly available through the others, so a small delta does not mean the model ignores that'
            ' signal.'
        ),
        '',
        '| group | channels | ' + ' | '.join(f'{n} ΔAP (sd) | {n} Δdir45 | {n} Δrecall20' for n in names) + ' |',
        '|---|---|' + '---|---|---|' * len(names),
    ]
    for g, ch in groups.items():
        c = [
            f"{rows[n]['groups'][g]['delta_mean']:+.4f} ({rows[n]['groups'][g]['delta_sd']:.4f}) |"
            f" {rows[n]['groups'][g]['dir_within45_delta_mean']:+.3f} |"
            f" {rows[n]['groups'][g]['recall_top20_delta_mean']:+.3f}"
            for n in names
        ]
        L.append(f'| {g} | {ch} | ' + ' | '.join(c) + ' |')
    L += [
        '',
        '| model | frame | tiles | ref band AP | stored best-ensemble AP | dir within 45° | recall top 20% |',
        '|---|---|---|---|---|---|---|',
    ]
    L += [
        f"| {n} | {r['frame']} | {r['n_tiles']} | {r['ref']['band_ap']:.4f} | {r['ref_stored_ap']:.4f} |"
        f" {r['ref']['dir_within45']:.3f} | {r['ref']['recall_top20']:.3f} |"
        for n, r in rows.items()
    ]
    (out/'ablation.md').write_text('\n'.join(L)+'\n')

    fig(rows, groups, a.figs)


def fig(rows, groups, figs):
    names = list(rows)
    plt.rcParams.update({'font.size': 8})
    f, ax = plt.subplots(figsize=(4.6, 2.6))
    gs = list(groups); yy = np.arange(len(gs)); h = 0.8/len(names)
    for k, n in enumerate(names):
        g = rows[n]['groups']
        ax.barh(yy+(k-(len(names)-1)/2)*h, [g[q]['delta_mean'] for q in gs], h, xerr=[g[q]['delta_sd'] for q in gs],
                label=f"{n} ({rows[n]['frame']}, ref {rows[n]['ref']['band_ap']:.3f})", error_kw=dict(lw=0.6))
    ax.set_yticks(yy); ax.set_yticklabels(gs); ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.axvline(0, color='k', lw=0.5)
    ax.set_xlabel('Δ band AP when the group is permuted across tiles')
    ax.legend(fontsize=6, loc='lower left', frameon=False)
    f.tight_layout()
    Path(figs).mkdir(parents=True, exist_ok=True)
    f.savefig(Path(figs)/'fig_ablation.pdf')


if __name__ == '__main__':
    main()
