"""gradient saliency on val_confirm. per best-epoch member, single un-flipped view: objective = sum of
logits over the target cells, g = d objective / d q with q = to_phys(X); saliency = |g| * sd_c, averaged over members.
features() thresholds PrevFireMask (`== 1`), which has no gradient, so the fire feature is passed straight through:
same forward value, gradient d objective / d prev lands on q's fire channel."""
from src.provenance import command
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.train64 import features, get_device
from src import p6 as P6, spread as S
from src.utils import git_sha
from scripts.p6_ablate import frame, nets, scene, physical, old_features

PHYS = ['elevation','pdsi','NDVI','pr','sph','tmmn','tmmx','erc','population','u','v','PrevFireMask']
GROUPS = dict(fire=['PrevFireMask'], terrain=['elevation'], vegetation=['NDVI'], drought=['pdsi','erc'],
              weather=['pr','sph','tmmn','tmmx'], wind=['u','v'], population=['population'])
_sd = {}


def sd_phys(old=False):
    # Full val_confirm physical-channel scale, matching each stack's wind clipping.
    if old not in _sd:
        x = np.load(P6.ROOT/'data/ndws_val.npz')['x']
        C = np.array(json.load(open(P6.ROOT/'data/splits/val_halves.json'))['val_confirm'])
        _sd[old] = physical(torch.as_tensor(x[C]),old).std((0,2,3))[:12].numpy()
    return _sd[old]


def saliency(name, X, t, bs=64):
    d = get_device()
    X, mask = torch.as_tensor(np.ascontiguousarray(X)), torch.as_tensor(np.asarray(t) != -1)
    acc = 0
    for net, cfg in nets(name):
        out = []
        for s in range(0,len(X),bs):
            q = physical(X[s:s+bs].to(d),'feats' not in cfg).requires_grad_(True)
            if 'feats' in cfg:
                f = features(q,cfg['feats'])
                f = torch.cat((f[:,:11],f[:,11:12]+q[:,11:12]-q[:,11:12].detach(),f[:,12:]),1)
                logits = net(f)[:,0]
            else:
                pad = (cfg['canvas']-64)//2
                logits = net(old_features(q,cfg))[:,0,pad:pad+64,pad:pad+64]
            obj = (logits*mask[s:s+bs].to(d)).sum()
            g, = torch.autograd.grad(obj,q)
            out.append(g[:,:12].abs().cpu())
        acc = acc+torch.cat(out).numpy()
    return acc/len(P6.FINAL[name])*sd_phys('feats' not in cfg)[None,:,None,None]


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out', default='reports/p6/saliency'); a.add_argument('--figs', default='reports/p6/figs')
    a.add_argument('--tiles', type=int); a.add_argument('--models', default='R5,cr25_A')
    a = a.parse_args()
    rows = {}
    for name in a.models.split(','):
        fr = frame(name)
        C, x, y, prev, geo, kw = scene(fr,a.tiles)
        s = saliency(name,x,S.target(y,prev,geo,**kw)).astype(np.float64)
        tot = s.sum((0,2,3))
        ch = dict(zip(PHYS,(tot/tot.sum()).tolist()))
        sm, dd = s.sum(1), np.round(geo['dist'])   # inf (no fire) never matches
        rows[name] = dict(
            frame=fr,
            n_tiles=len(C),
            channel_share=ch,
            group_share={g: sum(ch[c] for c in cs) for g, cs in GROUPS.items()},
            by_fire_dist=[float(sm[dd == k].mean()) for k in range(21)],
        )
        print(name, {g: round(v,3) for g, v in rows[name]['group_share'].items()}, flush=True)

    meta = dict(
        git_sha=git_sha(),
        cmd=command(),
        split='val_confirm',
        kind='best',
        tiles=a.tiles,
        device=str(get_device()),
        objective=(
            'sum of logits over target cells (t != -1; R5 F64 centre, cr25_A W48), best-epoch member, single un-flipped'
            ' view; gradient w.r.t. physical covariates and wind TO-vector; R5 uses raw fire, cr25_A fire threshold is'
            ' straight-through'
        ),
        norm=(
            '|g| * sd_c, sd_c = std of physical channel c over the full val_confirm tiles; mean over the five members; '
            'shares = channel sums over all cells and tiles / total; by_fire_dist = channel-summed saliency per cell, '
            'mean over cells at rounded distance k px from the nearest fire pixel'
        ),
        sd={n: dict(zip(PHYS, sd_phys(n == 'R5').tolist())) for n in rows},
    )
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'saliency.json').write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))

    names = list(rows)
    L = [
        '# Gradient saliency (val_confirm)',
        '',
        (
            'Five best-epoch nets (R5 `ckpt.pt`/`best_model`, cr25_A `model.pt`), single un-flipped view. Saliency = |d'
            ' objective / d q| times the physical-channel sd, objective = sum of logits over the target cells. R5 uses'
            ' raw fire; cr25_A uses a straight-through fire threshold. Gradients see local input sensitivity only: the'
            ' full-tile model also reads absolute position through zero padding (shift probe), which no input gradient'
            ' shows.'
        ),
        '',
        '| group | ' + ' | '.join(names) + ' |',
        '|---|' + '---|' * len(names),
    ]
    L += [f'| {g} | ' + ' | '.join(f"{rows[n]['group_share'][g]:.3f}" for n in names) + ' |' for g in GROUPS]
    L += ['', '| channel | ' + ' | '.join(names) + ' |', '|---|' + '---|'*len(names)]
    L += [f'| {c} | ' + ' | '.join(f"{rows[n]['channel_share'][c]:.3f}" for n in names) + ' |' for c in PHYS]
    (out/'saliency.md').write_text('\n'.join(L)+'\n')

    plt.rcParams.update({'font.size': 8})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    gs = list(GROUPS); xx = np.arange(len(gs)); w = 0.8/len(names)
    for k, n in enumerate(names):
        ax[0].bar(
            xx + (k - (len(names) - 1) / 2) * w,
            [rows[n]['group_share'][g] for g in gs],
            w,
            label=f"{n} ({rows[n]['frame']})",
        )
        by = np.array(rows[n]['by_fire_dist'])
        ax[1].plot(range(21), by/by.max(), marker='o', ms=2, label=n)
    ax[0].set_xticks(xx); ax[0].set_xticklabels(gs, rotation=35, ha='right'); ax[0].set_ylabel('share of saliency')
    ax[0].legend(fontsize=6, frameon=False)
    ax[1].set_xlabel('distance to nearest fire pixel (km)')
    ax[1].set_ylabel('saliency per cell (/ max)')
    ax[1].set_yscale('log')
    ax[1].axvline(5, color='grey', lw=0.5, ls='--'); ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    Path(a.figs).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.figs)/'fig_saliency.pdf')


if __name__ == '__main__':
    main()
