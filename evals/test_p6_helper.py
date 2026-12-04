"""E-P6-00: src/p6.py is the one trusted definition of the frozen ensembles, the 48x48 windows and the
fire-cluster bootstrap; these checks do not require the retrained maps.
E-P6-01: the ten retrained members match the frozen queue, and ref.json pins them.
D-033 defines the checkpoint construction. Every number is recomputed here from the member files and val labels."""
import ast
import json
import re
import warnings

import numpy as np
import pytest

from helpers import (ANCHOR, FIN, P6_DIRS, REF, ROOT, artifact, cut, ens_map, load_json, load_map, member_dir,
                     rule_map, run_audited, seed_tags, sha256, window_labels, windows)


def _p6():
    artifact(ROOT / 'src' / 'p6.py')
    from src import p6
    return p6


# ---- E-P6-00 --------------------------------------------------------------------------------------

def test_e00_windows_and_cut(p6val):
    P6, v = _p6(), p6val
    off = P6.windows(1877)
    assert off.dtype == np.int64 and np.array_equal(off, np.load(ROOT / 'climb/runs/cr25_A_s1/crop_off.npy'))
    t = P6.windows(1689)
    assert t.shape == (1689, 2) and t.min() >= 0 and t.max() <= 16
    assert np.array_equal(t, P6.windows(1689)) and np.array_equal(
        t, np.random.default_rng(0).integers(0, 17, (1689, 2))
    )
    xc, yc = P6.cut(v.x, off), P6.cut(v.y, off)
    assert xc.shape == (1877, 12, 48, 48) and yc.shape == (1877, 48, 48)
    for i in np.random.default_rng(7).choice(1877, 50, replace=False):
        r, c = off[i]
        assert np.array_equal(xc[i], v.x[i, :, r:r + 48, c:c + 48]), f'cut of x differs from direct slicing, tile {i}'
        assert np.array_equal(yc[i], v.y[i, r:r + 48, c:c + 48]), f'cut of y differs from direct slicing, tile {i}'
    assert np.array_equal(yc, cut(v.y, off)) and np.array_equal(
        off, windows(1877)
    )  # the independent's own copies agree


def test_e00_window_labels(p6val):
    P6, v = _p6(), p6val
    before = v.y.copy()
    yw = P6.window_labels(v.y, v.off)
    assert np.array_equal(v.y, before), 'window_labels modified its argument'
    masked = v.y.copy()
    masked[:, 30:35, 29:34] = -1
    r, c = v.off[:, 0], v.off[:, 1]
    assert yw.shape == (1877, 48, 48)
    for i in np.random.default_rng(8).choice(1877, 50, replace=False):
        assert np.array_equal(
            yw[i], masked[i, r[i] : r[i] + 48, c[i] : c[i] + 48]
        ), f'tile {i}: not "centre 5x5 to -1, then cut"'
    assert np.array_equal(yw, window_labels(v.y, v.off))
    assert (yw != P6.cut(v.y, v.off)).any(), 'the centre mask changed nothing'


@pytest.mark.parametrize('name', ['bandhv_pre', 'cr25_A_pre', 'R5'])
def test_e00_ens_is_member_mean(name):
    P6 = _p6()
    for kind in ('top3', 'best'):
        fname = 'probs_val_best.npy' if kind == 'best' and name in P6_DIRS else 'probs_val.npy'
        files = [ROOT / member_dir(name, t) / fname for t in seed_tags(name)]
        own = [np.load(f).astype(np.float32) for f in files]
        got = P6.members(name, 'val', kind)
        assert len(got) == 5 and all(g.dtype == np.float32 and np.array_equal(g, o) for g, o in zip(got, own)), \
            f'members({name}, val, {kind}) are not {[str(f.relative_to(ROOT)) for f in files]}'
        e = P6.ens(name, 'val', kind)
        assert e.dtype == np.float32 and e.shape == own[0].shape
        assert (
            np.abs(e - np.mean(own, 0)).max() <= 1e-7
        ), f'ens({name}, val, {kind}) is not the float32 probability mean'
        if kind == 'top3':
            assert np.array_equal(e, P6.ens(name, 'val')), 'kind must default to top3'
    if name in P6_DIRS:
        assert not np.array_equal(
            P6.ens(name, 'val', 'top3'), P6.ens(name, 'val', 'best')
        ), 'top3 and best are the same map'


def test_e00_final_lists_and_lazy_import(tmp_path):
    P6 = _p6()
    assert list(P6.FINAL['bandhv']) + list(P6.FINAL['cr25_A']) == FIN
    assert list(P6.FINAL['bandhv_pre']) == [f'climb/runs/sp2_bandhv_s{k}' for k in range(1, 6)]
    assert list(P6.FINAL['cr25_A_pre']) == [f'climb/runs/cr25_A_s{k}' for k in range(1, 6)]
    for r in ('R5', 'R6', 'R7', 'R7b'):
        assert list(P6.FINAL[r]) == [f'runs/{r}/s{k}' for k in range(5)]
    res, opened = run_audited('-c', 'from src import p6', [], tmp_path / 'open.log')
    assert res.returncode == 0, res.stderr[-2000:]
    hits = [p for p in opened if 'climb/runs' in p or p.endswith(('.npy', '.npz', '.pt'))]
    assert not hits, f'importing src.p6 opened {hits[:5]}'


def test_e00_fixed_anchors(p6val):
    """val_confirm, variant centre, recomputed from the output of P6.ens with the independent's own targets"""
    P6, v = _p6(), p6val
    got = {}
    for key in ANCHOR:
        name, *kind, frame = key.split(':')
        got[key] = v.ap(P6.ens(name, 'val', *kind), frame)
    bad = {k: (round(got[k], 5), ANCHOR[k]) for k in ANCHOR if abs(got[k] - ANCHOR[k]) > 1e-4}
    assert not bad, f'anchors off by more than 1e-4 (got, expected): {bad}'


def test_e00_boot_ap(p6val):
    from src.metrics import ap_pooled
    P6, v = _p6(), p6val
    p, t, g = P6.ens('bandhv_pre', 'val')[v.C], v.target()[v.C], v.groups[v.C]
    a = P6.boot_ap(p, t, g)
    assert a['ap'] == ap_pooled(p, t), 'boot_ap ap must be the exact pooled AP, not the histogram AP'
    assert a['lo'] < a['ap'] < a['hi']
    assert P6.boot_ap(p, t, g) == a and P6.boot_ap(p, t, g, seed=0) == a, 'same seed, different interval'
    assert (P6.boot_ap(p, t, g, seed=1)['lo'], P6.boot_ap(p, t, g, seed=1)['hi']) != (
        a['lo'],
        a['hi'],
    ), 'seed is ignored'
    tiles = P6.boot_ap(p, t, np.arange(len(g)))
    assert a['hi'] - a['lo'] > tiles['hi'] - tiles['lo'], 'fire-cluster interval is not wider than the tile interval'


def test_e00_boot_delta(p6val):
    from src.metrics import ap_pooled
    P6, v = _p6(), p6val
    t, g = v.target()[v.C], v.groups[v.C]
    p = P6.ens('bandhv_pre', 'val')[v.C]
    same = P6.boot_delta([p], [p], t, g)
    assert same['delta'] == 0 and same['lo'] <= 0 <= same['hi'] and list(same['per_seed']) == [0]
    f = v.frame('F64')
    q = rule_map(None, 'B_dist', f['x'], f['geo'])[v.C]
    d = P6.boot_delta([p], [q], t, g)
    exact = ap_pooled(p, t) - ap_pooled(q, t)
    assert d['lo'] > 0, f'bandhv_pre - B_dist: {d}'
    # delta is the histogram AP difference; B_dist takes a handful of tied values, where it is exact to about 2e-3 only
    assert (
        abs(d['per_seed'][0] - exact) <= 1e-9 and abs(d['delta'] - exact) <= 5e-3 and d['lo'] <= d['delta'] <= d['hi']
    )
    assert P6.boot_delta([p], [q], t, g) == d, 'same seed, different result'
    # five paired seeds: per_seed are exact AP differences and delta is their histogram-AP mean
    pa = [load_map('R7', s)[v.C] for s in seed_tags('R7')]
    pb = [load_map('R6', s)[v.C] for s in seed_tags('R6')]
    r = P6.boot_delta(pa, pb, t, g)
    exact = [ap_pooled(a, t) - ap_pooled(b, t) for a, b in zip(pa, pb)]
    assert len(r['per_seed']) == 5 and np.abs(np.subtract(r['per_seed'], exact)).max() <= 1e-9
    assert abs(r['delta'] - np.mean(exact)) <= 1e-3 and r['lo'] <= r['delta'] <= r['hi'] and 0 <= r['p'] <= 1
    rec = load_json(ROOT / 'reports/spread/contrasts.json')['confirm:centre:R7-R6']
    assert (
        abs(r['delta'] - rec['delta']) <= 1e-3 and abs(r['lo'] - rec['lo']) <= 3e-3 and abs(r['hi'] - rec['hi']) <= 3e-3
    ), f'R7-R6 on val_confirm {r} vs the recorded contrast {rec}'


def test_e00_no_test_access():
    """the helper cannot reach test labels: no test npz, no split-formatted npz path, labels read only by pin()"""
    text = artifact(ROOT / 'src' / 'p6.py').read_text()
    assert 'ndws_test' not in text, 'src/p6.py names ndws_test'
    assert not re.search(r'ndws_(\{|%|["\']\s*\+)', text), 'src/p6.py builds an npz path from a split name'
    assert 'load_split' not in text
    tree = ast.parse(text)
    inside = {id(n) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == 'pin' for n in ast.walk(f)}
    reads = [n.lineno for n in ast.walk(tree) if id(n) not in inside and (
        (isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == 'y')
        or (isinstance(n, ast.Constant) and isinstance(n.value, str) and re.search(r'ndws_\w+\.npz', n.value)))]
    assert not reads, f'src/p6.py reads data or labels from disk outside pin(): lines {reads}'


# ---- E-P6-01 --------------------------------------------------------------------------------------

FILES = ('model.pt', 'model_topk.pt', 'probs_val.npy', 'probs_val_best.npy')
PRE = dict(zip(FIN, [P6_DIRS[m].format(f's{k}') for m in ('bandhv_pre', 'cr25_A_pre') for k in range(1, 6)]))


@pytest.fixture(scope='module')
def ref():
    missing = [p for p in [ROOT / d / 'metrics.json' for d in FIN] + [REF] if not p.exists()]
    if missing:
        pytest.skip(f'ensemble artifacts missing: {missing[0]}, {len(missing)} in all')
    return load_json(REF)


def _own_ref(key, v):
    name, *kind, frame = key.split(':')
    return v.ap(ens_map(name, 'val', *kind), frame)


def _drop(cfg):
    return {k: v for k, v in cfg.items() if k != 'name'}


def test_e01_members_complete(ref):
    for d in FIN:
        for f in FILES + ('metrics.json',):
            artifact(ROOT / d / f)
        shape = (1877, 48, 48) if 'cr25' in d else (1877, 64, 64)
        for f in ('probs_val.npy', 'probs_val_best.npy'):
            p = np.load(ROOT / d / f)
            assert p.shape == shape and p.dtype == np.float16, f'{d}/{f}: {p.shape} {p.dtype}'
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, f'{d}/{f}: values outside [0,1]'
        if 'cr25' in d:
            assert np.array_equal(np.load(artifact(ROOT / d / 'crop_off.npy')), windows(1877)), f'{d}/crop_off.npy'
    P6 = _p6()
    assert np.array_equal(P6.windows(1877), windows(1877))


def test_e01_cfg_is_the_queued_retrain(ref):
    from src.train64 import BASE
    queue = {}
    for line in artifact(ROOT / 'queues' / 'train64_final.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            name, js = line.split('\t')
            queue[f'climb/runs/{name}'] = dict(BASE, **json.loads(js))
    assert sorted(queue) == sorted(FIN), 'queues/train64_final.txt does not hold exactly the ten fin members'
    for d in FIN:
        m, pre = load_json(ROOT / d / 'metrics.json'), load_json(ROOT / PRE[d] / 'metrics.json')
        assert m['cfg']['name'] == d.rsplit('/', 1)[-1]
        assert _drop(m['cfg']) == _drop(pre['cfg']), f'{d}: cfg differs from {PRE[d]}'
        assert _drop(m['cfg']) == _drop(queue[d]), f'{d}: cfg differs from its line in queues/train64_final.txt'
        assert len(m['curve']) == 25, f'{d}: {len(m["curve"])} epochs'
        assert (
            len(set(m['top_eps'])) == 3 and m['top_eps'][0] == m['best_ep']
        ), f'{d}: top_eps {m["top_eps"]}, best_ep {m["best_ep"]}'
        assert m['curve'][m['best_ep'] - 1] == max(m['curve']), f'{d}: best_ep is not the best val_search epoch'



def test_e01_topk_state0_is_model_pt(ref):
    import torch
    for d in FIN:
        top = torch.load(ROOT / d / 'model_topk.pt', map_location='cpu')
        best = torch.load(ROOT / d / 'model.pt', map_location='cpu')
        assert isinstance(top, list) and len(top) == 3 and all(isinstance(s, dict) for s in top), f'{d}/model_topk.pt'
        assert top[0].keys() == best.keys() and all(
            torch.equal(top[0][k], best[k]) for k in best
        ), f'{d}: state 0 is not model.pt'
        assert any(not torch.equal(top[1][k], best[k]) for k in best), f'{d}: state 1 equals the best state'


def test_e01_ref_json(ref, p6val):
    assert sorted(ref['members']) == sorted(FIN)
    same = {}
    for d, rec in ref['members'].items():
        m = load_json(ROOT / d / 'metrics.json')
        assert set(rec['files']) == set(FILES)
        bad = [f for f in FILES if rec['files'][f] != sha256(ROOT / d / f)]
        assert not bad, f'{d}: ref.json hash differs from the file on disk for {bad}'
        assert (
            _drop(rec['cfg']) == _drop(m['cfg']) and rec['best_ep'] == m['best_ep'] and rec['top_eps'] == m['top_eps']
        )
        assert rec['band_confirm'] == m['band_confirm']
        same[d] = all(sha256(ROOT / d / f) == sha256(ROOT / PRE[d] / f) for f in FILES if f != 'model_topk.pt')
        assert (
            rec['same_as_pre'] is same[d]
        ), f'{d}: same_as_pre {rec["same_as_pre"]}, independent hash comparison {same[d]}'
    assert ref['meta']['identical_to_pre'] is all(same.values())
    assert ref['meta']['queue'] == 'queues/train64_final.txt'
    keys = [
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
    ]
    assert sorted(ref['ref']) == sorted(keys)
    own = {k: _own_ref(k, p6val) for k in keys}
    bad = {k: (ref['ref'][k], own[k]) for k in keys if abs(ref['ref'][k] - own[k]) > 1e-6}
    assert not bad, f'ref values differ from the independent recompute by more than 1e-6 (ref.json, independent): {bad}'
    bad = {k: ref['ref'][k] for k in keys if k in ANCHOR and abs(ref['ref'][k] - ANCHOR[k]) > 1e-4}
    assert not bad, f'pre-retrain / R5 keys off the fixed anchors: {bad}'


def test_e01_band_confirm(ref, p6val):
    """metrics.json band_confirm is the AP of the stored top-3 map (float16 round trip, 5e-4)"""
    v = p6val
    for d in FIN:
        frame = 'W48' if 'cr25' in d else 'F64'
        got = v.ap(np.load(ROOT / d / 'probs_val.npy').astype(np.float32), frame)
        rec = load_json(ROOT / d / 'metrics.json')['band_confirm']
        assert abs(got - rec) <= 5e-4, f'{d}: band_confirm {rec} vs AP of probs_val.npy {got}'


def test_e01_report_shift_from_first_training(ref, p6val):
    """reported, never failing (D-033: the retrained members are final whatever they score)"""
    v = p6val
    print('\nmember                        max|fin-pre|  AP fin    AP pre    diff')
    for d in FIN:
        frame = 'W48' if 'cr25' in d else 'F64'
        a, b = (np.load(ROOT / r / 'probs_val.npy').astype(np.float32) for r in (d, PRE[d]))
        print(
            f'{d:30s}{np.abs(a - b).max():10.4f}{v.ap(a, frame):10.4f}'
            f'{v.ap(b, frame):10.4f}{v.ap(a, frame) - v.ap(b, frame):+10.4f}'
        )
    diffs = {
        k: ref['ref'][k] - ref['ref'][k.replace(':', '_pre:', 1)]
        for k in ('bandhv:top3:F64', 'bandhv:top3:W48', 'cr25_A:top3:W48')
    }
    print(
        'ensemble retrained - first training:',
        {k: round(d, 5) for k, d in diffs.items()},
        'identical_to_pre:',
        ref['meta']['identical_to_pre'],
    )
    if abs(diffs['bandhv:top3:F64']) > 0.010:
        warnings.warn(f'E-P6-01: bandhv:top3:F64 moved by {diffs["bandhv:top3:F64"]:+.4f} against the '
                      'first training; re-check the cfg item and tell the user. The models do not change (D-033).')
