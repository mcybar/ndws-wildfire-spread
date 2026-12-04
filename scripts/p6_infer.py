"""top-3 maps of the ten retrained members. val: rebuild and compare with the stored maps, write
no map. test: inputs only, write probs_test.npy (float16), test_windows.json, infer_manifest.json.
python -m scripts.p6_infer --split {val,test} [--root .] [--tiles N] [--out <root>/reports/p6/final] [--probs-dir <dir>]
"""

from src.provenance import command
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, torch
from src.train64 import build, predict, features, to_phys, get_device
from src import p6 as P6
from src.utils import git_sha

a = argparse.ArgumentParser()
a.add_argument('--split', choices=['val','test'], required=True)
a.add_argument('--root', default='.')
a.add_argument('--tiles', type=int, default=0)
a.add_argument('--out', default=None)
a.add_argument('--probs-dir', default=None)
a = a.parse_args()
root = Path(a.root)
out = Path(a.out) if a.out else root/'reports/p6/final'
d = get_device()

x = np.load(root/f'data/ndws_{a.split}.npz')['x']   # inputs only
N = len(x)
off = P6.windows(N)   # windows over the whole split, then the --tiles cut
n = a.tiles or N
X64 = torch.as_tensor(np.ascontiguousarray(x[:n])).to(d)
X48 = torch.as_tensor(np.ascontiguousarray(P6.cut(x[:n], off[:n]))).to(d)
del x


def top3(m):
    cfg = json.load(open(root/m/'metrics.json'))['cfg']
    X = X48 if 'cr25' in m else X64
    model = build(cfg, features(to_phys(X[:2]), cfg['feats']).shape[1]).to(d)
    sds = torch.load(root/m/'model_topk.pt', map_location=d)
    maps = []
    for sd in sds:
        model.load_state_dict(sd); maps.append(predict(model, X, cfg))
    return cfg, sds, maps


meta = dict(git_sha=git_sha(), cmd=command(), device=str(d), created=time.strftime('%Y-%m-%d %H:%M:%S'), n_tiles=n)
out.mkdir(parents=True, exist_ok=True)
mem = P6.FINAL['bandhv']+P6.FINAL['cr25_A']

if a.split == 'val':
    res = {}
    for m in mem:
        cfg, sds, maps = top3(m)
        stored = np.load(root/m/'probs_val.npy')[:n].astype(np.float32)
        best = np.load(root/m/'probs_val_best.npy')[:n].astype(np.float32)
        mp = torch.load(root/m/'model.pt', map_location='cpu')
        s0 = sds[0]
        same = mp.keys() == s0.keys() and all(torch.equal(mp[k], s0[k].cpu()) for k in mp)
        res[m] = dict(
            val_repro_max_abs=float(np.abs(np.mean(maps, 0) - stored).max()),
            val_repro_best_max_abs=float(np.abs(maps[0] - best).max()),
            top3_vs_best_max_abs=float(np.abs(np.mean(maps, 0) - best).max()),  # how far apart the two kinds are
            state0_is_model_pt=bool(same),
            n_states=len(sds),
            top_eps=json.load(open(root / m / 'metrics.json'))['top_eps'],
        )
        r = res[m]
        print(
            f"{m}  top3 {r['val_repro_max_abs']:.2e}  best {r['val_repro_best_max_abs']:.2e}  top3-best"
            f" {r['top3_vs_best_max_abs']:.3f}  state0=model.pt {r['state0_is_model_pt']}  states {r['n_states']}",
            flush=True,
        )
    meta['limit'] = 2e-3
    (out/'infer_val_check.json').write_text(json.dumps(dict(meta=meta, members=res), indent=1))
    ok = all(
        r['val_repro_max_abs'] <= 2e-3 and r['val_repro_best_max_abs'] <= 2e-3 and r['state0_is_model_pt']
        for r in res.values()
    )
    print('val reproduction', 'ok' if ok else 'FAILED', '->', out/'infer_val_check.json')
    sys.exit(0 if ok else 1)

chk = out/'infer_val_check.json'
val = json.load(open(chk))['members'] if chk.exists() else {}
meta['ref_sha256'] = P6.sha256(root/'reports/p6/final/ref.json')
win = dict(n=N, c=48, seed=0, sha256=hashlib.sha256(off.astype(np.int64).tobytes()).hexdigest())
models = {}
for m in mem:
    cfg, sds, maps = top3(m)
    p = np.mean(maps, 0).astype(np.float16)
    f = Path(a.probs_dir)/Path(m).name/'probs_test.npy' if a.probs_dir else root/m/'probs_test.npy'
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, p)
    models[m] = dict(
        cfg=cfg,
        top_eps=json.load(open(root / m / 'metrics.json'))['top_eps'],
        topk_sha256=P6.sha256(root / m / 'model_topk.pt'),
        val_repro_max_abs=val.get(m, {}).get('val_repro_max_abs'),
        probs_test=dict(
            path=str(f) if a.probs_dir else f'{m}/probs_test.npy',
            sha256=P6.sha256(f),
            shape=list(p.shape),
            dtype=str(p.dtype),
        ),
    )
    print(m, p.shape, p.dtype, flush=True)
ex = [f'runs/{r}/s0/probs_test.npy' for r in ('R1', 'R3', 'R4')] + [
    f'runs/{r}/s{k}/probs_test.npy' for r in ('R5', 'R6', 'R7', 'R7b') for k in range(5)
]
(out / 'test_windows.json').write_text(
    json.dumps(
        dict(
            win,
            rule='np.random.default_rng(0).integers(0,65-48,(n,2)); col 0 = row offset, col 1 = col offset',
            off=off.tolist(),
        ),
        indent=1,
    )
)
(out/'infer_manifest.json').write_text(json.dumps(dict(meta=meta, windows=win, models=models,
                                                       existing={e: P6.sha256(root/e) for e in ex}), indent=1))
print('test maps', len(models), '->', out/'infer_manifest.json')
