"""ALLPIX frame of p6_final on the training split, for the benchmark table rows (R1, R3, R4, R5 ensemble).
no train maps are stored, so rebuild them from the saved models; each rebuild is first checked against probs_val.npy.
python -m scripts.p6_trainscore [--root .] [--limit N]   -> reports/p6/final/train.json"""
from src.provenance import command
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from src import p6 as P6
from src.baselines import persistence, predict_logreg
from src.evaluate import predict
from src.train import make_model
from src.utils import get_device, git_sha
from scripts.p6_final import allpix_cell

a = argparse.ArgumentParser()
a.add_argument('--root', default='.')
a.add_argument('--limit', type=int, default=0)
a = a.parse_args()
root = Path(a.root)
dev = get_device()


def net(run):
    ckpt = torch.load(root/run/'ckpt.pt', map_location='cpu', weights_only=False)
    model = make_model(ckpt['config'], ckpt['seed']).to(dev)
    model.load_state_dict(ckpt['best_model'])
    with torch.no_grad():
        return lambda x: predict(model, x, ckpt['config'], dev, seed=ckpt['seed'])


def r3():
    z = np.load(root/'runs/R3/s0/logreg.npz')
    m = LogisticRegression()
    m.coef_, m.intercept_, m.classes_ = z['coef'], z['intercept'], z['classes']
    return lambda x: predict_logreg(m, x)


rows = {
    'R1_s0': [('runs/R1/s0', persistence)],
    'R3_s0': [('runs/R3/s0', r3())],
    'R4_s0': [('runs/R4/s0', net('runs/R4/s0'))],
    'R5_ens': [(d, net(d)) for d in P6.FINAL['R5']],
}

xv = np.load(root/'data/ndws_val.npz')['x'][:a.limit or None]
z = np.load(root/'data/ndws_train.npz')
x, y = z['x'][:a.limit or None], z['y'][:a.limit or None]
n = len(x)
yc = y.copy(); yc[:,32,31] = -1
offs = [np.random.default_rng(100+k).integers(0,33,(n,2)) for k in range(5)]   # same draws rule as p6_final
out, repro = {}, {}
with torch.no_grad():
    for row, mem in rows.items():
        for d, f in mem:   # the rebuilt map has to match the stored val map before we trust it on train
            repro[d] = float(np.abs(f(xv)-np.load(root/d/'probs_val.npy')[:len(xv)].astype(np.float32)).max())
            assert repro[d] <= 2e-3, (d, repro[d])
        p = np.mean([f(x) for d, f in mem], 0, dtype=np.float32)
        per = [allpix_cell(P6.cut(p, o, 32), P6.cut(y, o, 32)) for o in offs]
        crop = {k: float(np.mean([q[k] for q in per])) for k in ('ap','keras_pr_auc','base_rate')}
        crop['keras_pr_auc_sd'] = float(np.std([q['keras_pr_auc'] for q in per]))
        out[row] = dict(
            full64=dict(train=allpix_cell(p, y)),
            full64_nocentre=dict(train=allpix_cell(p, yc)),
            crop32=dict(train=crop),
        )
        print(
            row,
            f"full64 {out[row]['full64']['train']['keras_pr_auc']:.4f}  crop32 {crop['keras_pr_auc']:.4f}",
            flush=True,
        )

meta = dict(
    split='train',
    git_sha=git_sha(),
    cmd=command(),
    device=str(dev),
    created=time.strftime('%Y-%m-%d %H:%M:%S'),
    n_tiles=n,
    val_repro_max_abs=repro,
)
dest = root/'reports/p6/final'/('train.json' if not a.limit else f'train_limit{a.limit}.json')
dest.write_text(json.dumps(dict(meta=meta, frames=dict(ALLPIX=out)), indent=1))
print('wrote', dest)
