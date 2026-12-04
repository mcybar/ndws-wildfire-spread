"""Frozen ensembles, seeded evaluation windows, fire-cluster bootstrap, and manifests."""
from src.provenance import command
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
from src import metrics

ROOT = Path(__file__).resolve().parents[1]
FINAL = {'bandhv': [f'climb/runs/fin_bandhv_s{k}' for k in range(1,6)],
         'cr25_A': [f'climb/runs/fin_cr25_s{k}' for k in range(1,6)],
         'bandhv_pre': [f'climb/runs/sp2_bandhv_s{k}' for k in range(1,6)],
         'cr25_A_pre': [f'climb/runs/cr25_A_s{k}' for k in range(1,6)]}
for r in ('R5','R6','R7','R7b'):
    FINAL[r] = [f'runs/{r}/s{k}' for k in range(5)]
TOPK = ('bandhv','cr25_A','bandhv_pre','cr25_A_pre')


def windows(n, c=48, seed=0):
    return np.random.default_rng(seed).integers(0,65-c,(n,2)).astype(np.int64)


def cut(a, off, c=48):
    r = np.arange(c)
    n = np.arange(len(off))[:,None,None]
    rows, cols = off[:,0,None,None]+r[:,None], off[:,1,None,None]+r[None]
    if a.ndim == 4:
        return a.transpose(0,2,3,1)[n,rows,cols].transpose(0,3,1,2)
    return a[n,rows,cols]


def window_labels(y, off, c=48):
    yc = y.copy()
    yc[:,30:35,29:34] = -1
    return cut(yc, off, c)


def members(name, split, kind='top3', root=ROOT):
    f = f'probs_{split}.npy'
    if name in TOPK and kind == 'best':
        f = 'probs_val_best.npy'
    return [np.load(Path(root)/d/f).astype(np.float32) for d in FINAL[name]]


def ens(name, split, kind='top3', root=ROOT):
    return np.mean(members(name, split, kind, root), 0, dtype=np.float32).astype(np.float32)


def _groups(h, groups):
    _, gi = np.unique(groups, return_inverse=True)
    g = np.zeros((gi.max()+1, *h.shape[1:]), np.float64)
    np.add.at(g, gi, h)
    return g


def boot_ap(p, t, groups, B=2000, seed=0):
    edges = metrics.quantile_edges(p[t != -1])
    g = _groups(metrics.tile_hist(p, t, edges), groups)
    ng = len(g)
    w = np.random.default_rng(seed).multinomial(ng, np.full(ng,1/ng), size=B)
    draws = (w@g.reshape(ng,-1)).reshape(B,*g.shape[1:])
    lo, hi = np.quantile(metrics._hist_ap(draws), [0.025,0.975])
    return dict(ap=metrics.ap_pooled(p, t), lo=float(lo), hi=float(hi))


def boot_delta(pa, pb, t, groups, B=2000, seed=0):
    keep = t != -1
    edges = metrics.quantile_edges(np.concatenate([np.stack(pa), np.stack(pb)])[:,keep])
    ha = np.stack([metrics.tile_hist(p, t, edges) for p in pa])
    hb = np.stack([metrics.tile_hist(p, t, edges) for p in pb])
    r = metrics.paired_bootstrap(ha, hb, groups, B=B, seed=seed)
    r['per_seed'] = [metrics.ap_pooled(a, t)-metrics.ap_pooled(b, t) for a, b in zip(pa, pb)]
    return r


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1<<20), b''):
            h.update(b)
    return h.hexdigest()


def pin(out=ROOT/'reports/p6/final'):
    from src import spread
    from src.utils import git_sha
    z = np.load(ROOT/'data/ndws_val.npz')
    x, y = z['x'], z['y']   # the only label read in this file
    C = np.array(json.load(open(ROOT/'data/splits/val_halves.json'))['val_confirm'])
    off = windows(len(y))
    prev = x[:,11]
    geo = spread.geometry(prev)
    t64 = spread.target(y, prev, geo, km=5, mask_centre=True)
    prevw = cut(x, off)[:,11]
    geow = spread.geometry(prevw)
    t48 = spread.target(window_labels(y, off), prevw, geow, km=5)
    files = ('model.pt','model_topk.pt','probs_val.npy','probs_val_best.npy')
    import torch
    mem, same = {}, []
    for fin, pre in zip(FINAL['bandhv']+FINAL['cr25_A'], FINAL['bandhv_pre']+FINAL['cr25_A_pre']):
        m = json.load(open(ROOT/fin/'metrics.json'))
        mp = json.load(open(ROOT/pre/'metrics.json'))
        for f in files:
            assert (ROOT/fin/f).exists(), f'{fin}/{f}'
        assert {k: v for k, v in m['cfg'].items() if k != 'name'} == {
            k: v for k, v in mp['cfg'].items() if k != 'name'
        }, fin
        assert m['top_eps'][0] == m['best_ep'], fin
        assert len(torch.load(ROOT/fin/'model_topk.pt', map_location='cpu')) == 3, fin
        if 'cr25' in fin:
            assert np.array_equal(np.load(ROOT/fin/'crop_off.npy'), windows(1877)), fin
        h = {f: sha256(ROOT/fin/f) for f in files}
        s = all(h[f] == sha256(ROOT/pre/f) for f in files if f != 'model_topk.pt')
        same.append(s)
        mem[fin] = dict(
            cfg=m['cfg'],
            best_ep=m['best_ep'],
            top_eps=m['top_eps'],
            band_confirm=m['band_confirm'],
            files=h,
            same_as_pre=s,
        )
    def ap(p, frame):
        if frame == 'W48':
            return metrics.ap_pooled(p[C] if p.shape[-1] == 48 else cut(p, off)[C], t48[C])
        return metrics.ap_pooled(p[C], t64[C])
    ref = {}
    for key in (
        'bandhv:top3:F64',
        'bandhv:top3:W48',
        'bandhv:best:F64',
        'bandhv:best:W48',
        'cr25_A:top3:W48',
        'cr25_A:best:W48',
        'bandhv_pre:top3:F64',
        'bandhv_pre:top3:W48',
        'cr25_A_pre:top3:W48',
        'R5:F64',
    ):
        name, *kind, frame = key.split(':')
        ref[key] = ap(ens(name, 'val', *kind), frame)
    meta = dict(
        git_sha=git_sha(),
        cmd=command(),
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        queue='queues/train64_final.txt',
        identical_to_pre=all(same),
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'ref.json').write_text(json.dumps(dict(meta=meta, members=mem, ref=ref), indent=1))
    return ref


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pin', action='store_true')
    parser.add_argument('--out', default=str(ROOT/'reports/p6/final'))
    args = parser.parse_args()
    if args.pin:
        print(json.dumps(pin(args.out), indent=1))
