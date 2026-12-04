"""ALLPIX frame (full64, crop32) of the bandhv ensemble on train, dev_confirm and test, for the benchmark table.
Dev and test use the stored top-3 maps; train maps are rebuilt from model_topk.pt,
each member checked against probs_val.npy first.
python -m scripts.p6_bandhv_allpix [--root .] [--limit N]   -> reports/p6/final/allpix_bandhv.json"""

from src.provenance import command, require_unseal
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from src.train64 import build, predict, features, to_phys, get_device
from src import p6 as P6
from src.utils import git_sha
from scripts.p6_final import allpix_cell

a = argparse.ArgumentParser()
a.add_argument('--root', default='.')
a.add_argument('--limit', type=int, default=0)
a = a.parse_args()
root = Path(a.root)
test_split = 'test'
require_unseal(test_split, root)
d = get_device()


def score(p, y):
    n = len(y)
    offs = [np.random.default_rng(100+k).integers(0,33,(n,2)) for k in range(5)]   # same draws rule as p6_final
    per = [allpix_cell(P6.cut(p, o, 32), P6.cut(y, o, 32)) for o in offs]
    crop = {k: float(np.mean([q[k] for q in per])) for k in ('ap','keras_pr_auc','base_rate')}
    crop['keras_pr_auc_sd'] = float(np.std([q['keras_pr_auc'] for q in per]))
    return allpix_cell(p, y), crop


def top3(m, x):
    cfg = json.load(open(root/m/'metrics.json'))['cfg']
    X = torch.as_tensor(np.ascontiguousarray(x)).to(d)
    model = build(cfg, features(to_phys(X[:2]), cfg['feats']).shape[1]).to(d)
    maps = []
    with torch.no_grad():
        for sd in torch.load(root/m/'model_topk.pt', map_location=d):
            model.load_state_dict(sd); maps.append(predict(model, X, cfg))
    return np.mean(maps, 0).astype(np.float32)


out = {'full64': {}, 'crop32': {}}
lim = a.limit or None
for split, sub in (('val', 'confirm'), ('test', 'test')):
    y = np.load(root/f'data/ndws_{split}.npz')['y']
    p = P6.ens('bandhv', split, root=root)
    if split == 'val':
        idx = np.asarray(json.load(open(root/'data/splits/val_halves.json'))['val_confirm'])
        p, y = p[idx], y[idx]
    out['full64'][sub], out['crop32'][sub] = score(p, y)

xv = np.load(root/'data/ndws_val.npz')['x'][:64]
repro = {}
for m in P6.FINAL['bandhv']:
    repro[m] = float(np.abs(top3(m, xv)-np.load(root/m/'probs_val.npy')[:64].astype(np.float32)).max())
    assert repro[m] <= 2e-3, (m, repro[m])
z = np.load(root/'data/ndws_train.npz')
x, y = z['x'][:lim], z['y'][:lim]
p = np.mean(
    [np.concatenate([top3(m, x[s : s + 2048]) for s in range(0, len(x), 2048)]) for m in P6.FINAL['bandhv']],
    0,
    dtype=np.float32,
)
out['full64']['train'], out['crop32']['train'] = score(p, y)
for c in out: print(c, {s: round(v['keras_pr_auc'], 4) for s, v in out[c].items()}, flush=True)

meta = dict(
    git_sha=git_sha(),
    cmd=command(),
    device=str(d),
    created=time.strftime('%Y-%m-%d %H:%M:%S'),
    n_train=len(x),
    val_repro_max_abs=repro,
)
dest = root/'reports/p6/final'/('allpix_bandhv.json' if not a.limit else f'allpix_bandhv_limit{a.limit}.json')
dest.write_text(json.dumps(dict(meta=meta, frames=dict(ALLPIX=dict(bandhv_ens=out))), indent=1))
print('wrote', dest)
