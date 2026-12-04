"""E-P6-41: the test maps are the pinned retrained models' top-3 outputs on the frozen
inputs, reproducibly. Reads test inputs only (`x`); the label key of the test npz is never touched.
Checkpoint construction follows D-033."""
import hashlib

import numpy as np

from helpers import (
    FIN,
    P6DIR,
    REF,
    ROOT,
    artifact,
    cut,
    data_path,
    ens_map,
    infer_states,
    load_json,
    load_map,
    once,
    pinned,
    seed_tags,
    sha256,
    windows,
)

FINAL = P6DIR / 'final'
EXISTING = [f'runs/{r}/s0/probs_test.npy' for r in ('R1', 'R3', 'R4')] + \
           [f'runs/{r}/s{k}/probs_test.npy' for r in ('R5', 'R6', 'R7', 'R7b') for k in range(5)]


@once
def _manifest():
    pinned()
    return load_json(artifact(FINAL / 'infer_manifest.json'))


@once
def _test_x():
    with np.load(data_path('test')) as d:
        return d['x']                               # inputs only


def _entry(models, member):
    name = member.rsplit('/', 1)[-1]
    hits = [v for k, v in models.items() if k.rstrip('/').rsplit('/', 1)[-1] == name]
    assert len(hits) == 1, f'manifest models: {len(hits)} entries for {name}'
    return hits[0]


def _records(obj, path=''):
    """every dict of a json object that carries a val reproduction check, with its path"""
    if isinstance(obj, dict):
        if 'val_repro_max_abs' in obj:
            yield path, obj
        for k, v in obj.items():
            yield from _records(v, f'{path}/{k}')


def test_e41_test_windows():
    pinned()
    doc = load_json(artifact(FINAL / 'test_windows.json'))
    off = np.random.default_rng(0).integers(0, 17, (1689, 2))
    assert (doc['n'], doc['c'], doc['seed']) == (1689, 48, 0) and doc.get('rule')
    assert np.array_equal(np.asarray(doc['off']), off), 'test windows are not default_rng(0).integers(0,17,(1689,2))'
    digest = hashlib.sha256(off.astype(np.int64).tobytes()).hexdigest()
    assert doc['sha256'] == digest, 'sha256 is not that of the int64 offset bytes'
    w = _manifest()['windows']
    assert (w['n'], w['c'], w['seed'], w['sha256']) == (1689, 48, 0, digest)


def test_e41_val_reproduction_recorded():
    pinned()
    recs = dict(_records(load_json(artifact(FINAL / 'infer_val_check.json'))))
    for d in FIN:
        name = d.rsplit('/', 1)[-1]
        mine = [r for path, r in recs.items() if name in path.split('/')  or path.endswith(name)]
        assert len(mine) == 1, f'infer_val_check.json: {len(mine)} records for {name}'
        r = mine[0]
        assert r['val_repro_max_abs'] <= 2e-3 and r['val_repro_best_max_abs'] <= 2e-3, f'{name}: {r}'
        assert r['state0_is_model_pt'] is True, f'{name}: state 0 of model_topk.pt is not model.pt'
    assert len(recs) == 10, f'{len(recs)} member records'


def test_e41_own_val_inference_tells_top3_from_best(p6val):
    """independent CPU inference on val tiles 0..47: the mean of the three saved states is probs_val.npy, state 0 alone
    is probs_val_best.npy, and the two constructions are far apart, so the check can tell them apart"""
    pinned()
    v = p6val
    for member in ('climb/runs/fin_bandhv_s3', 'climb/runs/fin_cr25_s2'):
        x = (cut(v.x, v.off) if 'cr25' in member else v.x)[:48]
        states = infer_states(member, x, 'topk')
        top3, best = (
            np.load(ROOT / member / f)[:48].astype(np.float32) for f in ('probs_val.npy', 'probs_val_best.npy')
        )
        assert len(states) == 3
        assert (
            np.abs(np.mean(states, 0) - top3).max() <= 2e-3
        ), f'{member}: mean of the three states is not probs_val.npy'
        assert np.abs(states[0] - best).max() <= 2e-3, f'{member}: state 0 is not probs_val_best.npy'
        assert (
            np.abs(states[0] - top3).max() > 2e-3
        ), f'{member}: best-epoch map equals the top-3 map; the check cannot separate them'


def test_e41_test_maps_and_manifest():
    man, ref = _manifest(), pinned()
    assert man['meta']['ref_sha256'] == ref.get('meta', {}).get(
        'original_ref_sha256', sha256(REF)
    ), 'manifest was written against another ref.json'
    assert man['meta'].get('git_sha') and len(man['models']) == 10
    for d in FIN:
        f = artifact(ROOT / d / 'probs_test.npy')
        p = np.load(f)
        shape = (1689, 48, 48) if 'cr25' in d else (1689, 64, 64)
        assert p.shape == shape and p.dtype == np.float16, f'{f}: {p.shape} {p.dtype}'
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, f'{f}: values outside [0,1]'
        e, m = _entry(man['models'], d), load_json(ROOT / d / 'metrics.json')
        assert e['probs_test']['sha256'] == sha256(f), f'{d}: probs_test.npy changed since the manifest'
        assert tuple(e['probs_test']['shape']) == shape and e['probs_test']['dtype'] == 'float16'
        assert (
            ROOT / e['probs_test']['path']
        ).resolve() == f.resolve(), f'{d}: manifest path {e["probs_test"]["path"]}'
        assert (
            e['topk_sha256'] == sha256(ROOT / d / 'model_topk.pt') == ref['members'][d]['files']['model_topk.pt']
        ), f'{d}: model_topk.pt is not the pinned one'
        assert e['top_eps'] == m['top_eps'] and e['cfg'] == m['cfg'] and e['val_repro_max_abs'] <= 2e-3


def test_e41_own_test_inference():
    """independent CPU top-3 inference on test tiles 0..47 (inputs only) for two members of each model"""
    pinned()
    x = _test_x()[:48]
    xw = cut(_test_x(), windows(1689))[:48]
    for member in (
        'climb/runs/fin_bandhv_s1',
        'climb/runs/fin_bandhv_s4',
        'climb/runs/fin_cr25_s2',
        'climb/runs/fin_cr25_s5',
    ):
        stored = np.load(artifact(ROOT / member / 'probs_test.npy'))[:48].astype(np.float32)
        own = np.mean(infer_states(member, xw if 'cr25' in member else x, 'topk'), 0)
        assert (
            np.abs(own - stored).max() <= 2e-3
        ), f'{member}: stored test map differs from top-3 inference by {np.abs(own - stored).max():.4f}'


def test_e41_existing_maps_hashed():
    existing = {k.split('runs/', 1)[-1]: v for k, v in _manifest()['existing'].items()}
    want = {k.split('runs/', 1)[-1]: sha256(artifact(ROOT / k)) for k in EXISTING}
    assert sorted(existing) == sorted(want), f'manifest `existing` lists {sorted(existing)}'
    bad = [k for k in want if existing[k] != want[k]]
    assert not bad, f'hash differs from the file on disk: {bad}'


def test_e41_label_free_plausibility(p6val):
    """mean predicted probability on band cells (band from PrevFireMask alone) on test within a factor 2 of val"""
    from src import spread as S
    pinned()
    v, xt = p6val, _test_x()

    def band_mean(p, prev):
        d = S.geometry(prev)['dist']
        return float(p[(prev != 1) & (d > 0) & (d <= 5)].mean())

    for name in ('bandhv', 'cr25_A'):
        win = name == 'cr25_A'
        prev_v, prev_t = (cut(a, o)[:, 11] if win else a[:, 11] for a, o in ((v.x, v.off), (xt, windows(1689))))
        test = np.mean([load_map(name, s, 'test') for s in seed_tags(name)], 0)
        a, b = band_mean(ens_map(name), prev_v), band_mean(test, prev_t)
        assert 0.5 <= b / a <= 2, f'{name}: mean band probability {b:.4f} on test vs {a:.4f} on val'
