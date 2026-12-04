"""Configs, end-to-end CPU training checks and run-directory outputs."""
import os
import re
import subprocess

import numpy as np
import pytest
import yaml
from sklearn.metrics import average_precision_score

from helpers import N_SPLIT, PY, ROOT, VAL_KEYS, clean_env, find_key, load_json

ROWS = ['R5', 'R6', 'R7', 'R7b', 'R10a'] + [f'a{i}' for i in range(1, 10)]
MODES = {'none', 'random', 'aligned', 'placebo', 'snap90', 'snap45', 'jitter', 'tau', 'randrot90', 'aligned90'}
# Per-row config keys; any other key must override a knob declared in base.yaml.
DECLARED = {
    'row',
    'angle_mode',
    'angle_kw',
    'angle_kwargs',
    'seeds',
    'extra_channel',
    'model',
    'advect_c',
    'advect_steps',
    'wind_shuffle',
}
TOP_KEYS = {'row', 'seed', 'git_sha', 'device', 'wall_s', 'epochs', 'best_epoch', 'params', 'config', 'val', 'curves',
            'order_probe'}
# force cpu through get_device()'s NDWS_DEVICE switch
SMOKE_ENV = {'NDWS_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
LIMIT = 64


# ---- configs ------------------------------------------------------------------------------------

def _configs():
    base = yaml.safe_load((ROOT / 'configs' / 'base.yaml').read_text())
    rows = {p.stem: yaml.safe_load(p.read_text()) or {} for p in sorted((ROOT / 'configs').glob('*.yaml'))
            if p.stem != 'base'}
    return base, rows


def _files_for(rows, rid):
    return {k: v for k, v in rows.items() if re.fullmatch(rf'{rid}([_-].*)?', k)}


def test_row_configs_load_and_declare_only_diffs():
    base, rows = _configs()
    assert isinstance(base, dict) and base
    for rid in ROWS:
        assert _files_for(rows, rid), f'no config for row {rid}'
    for name, cfg in rows.items():
        assert isinstance(cfg, dict) and 'row' in cfg, name
        extra = set(cfg) - DECLARED - set(base)
        assert not extra, f'{name}: undeclared keys {extra}'
        mode = {**base, **cfg}.get('angle_mode')
        assert mode in MODES, (name, mode)


def test_main_rows_differ_only_in_angle_schedule():
    base, rows = _configs()
    want = {'R5': 'none', 'R6': 'random', 'R7': 'aligned', 'R7b': 'placebo'}
    for rid, mode in want.items():
        cfg = rows[rid]
        assert {**base, **cfg}['angle_mode'] == mode, rid
        assert (
            set(cfg) - {'row', 'seeds', 'angle_mode'} == set()
        ), f'{rid} differs from base by more than the angle: {cfg}'


def test_ablation_configs():
    base, rows = _configs()
    res = {k: {**base, **v} for k, v in rows.items()}
    modes = lambda rid: {res[k]['angle_mode'] for k in _files_for(rows, rid)}  # noqa: E731
    assert 'randrot90' in modes('a3') and modes('a3') & {'aligned90', 'snap90'}, modes('a3')
    assert 'snap45' in modes('a4')
    taus = {v for k in _files_for(rows, 'a5') for _, v in find_key(res[k], lambda key: key == 'tau')}
    assert modes('a5') == {'tau'} and taus & {1, 2, 3}, taus
    deltas = {v for k in _files_for(rows, 'a8') for _, v in find_key(res[k], lambda key: key == 'delta')}
    assert modes('a8') == {'jitter'} and deltas & {15, 45}, deltas
    has_extra = lambda rid: all(
        res[k].get('extra_channel') not in (None, 'none') for k in _files_for(rows, rid)
    )  # noqa: E731
    assert modes('R10a') == {'random'} and has_extra('R10a')
    assert modes('a9') == {'aligned'} and has_extra('a9')


# ---- CPU smoke run ---------------------------------------------------------------------------------

def _smoke(row, out, seed=0, limit=LIMIT):
    cmd = [PY, '-m', 'src.train', '--config', f'configs/{row}.yaml', '--seed', str(seed), '--epochs', '1',
           '--limit', str(limit), '--out', str(out)]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800,
                         env={**os.environ, **SMOKE_ENV})
    assert res.returncode == 0, f'{" ".join(cmd)}\n{res.stderr[-4000:]}'
    found = list(out.rglob('metrics.json'))
    assert len(found) == 1, found
    return found[0].parent


@pytest.fixture(scope='module')
def r7_run(real_data, tmp_path_factory):
    return _smoke('R7', tmp_path_factory.mktemp('smoke_R7'))


@pytest.fixture(scope='module')
def r6_run(real_data, tmp_path_factory):
    return _smoke('R6', tmp_path_factory.mktemp('smoke_R6'))


def test_smoke_artifacts(r7_run):
    for f in ('config.yaml', 'metrics.json', 'probs_val.npy', 'probs_test.npy', 'ckpt.pt'):
        assert (r7_run / f).exists(), f
    cfg = yaml.safe_load((r7_run / 'config.yaml').read_text())
    assert cfg['row'] == 'R7' and cfg['angle_mode'] == 'aligned'


def test_smoke_metrics_schema(r7_run):
    m = load_json(r7_run / 'metrics.json')
    assert TOP_KEYS <= set(m), TOP_KEYS - set(m)
    assert set(VAL_KEYS) <= set(m['val']), set(VAL_KEYS) - set(m['val'])
    assert {'epoch', 'train_loss', 'val_ap'} <= set(m['curves'])
    assert m['row'] == 'R7' and m['seed'] == 0 and m['epochs'] == 1 and m['device'] == 'cpu'
    assert len(m['curves']['epoch']) == 1 and m['best_epoch'] in m['curves']['epoch']
    assert 0 <= m['val']['ap_pooled'] <= 1 and np.isfinite(m['curves']['train_loss']).all()
    probe = m['order_probe']
    idx = probe['first_idx']
    assert len(idx) == 32 and len(set(idx)) == 32 and all(isinstance(i, int) and 0 <= i < N_SPLIT['train'] for i in idx)
    assert isinstance(probe['flip_sum'], int) and 0 <= probe['flip_sum']


def test_smoke_no_test_metrics(r7_run):
    m = load_json(r7_run / 'metrics.json')
    m.pop('config', None)
    hits = [k for k, _ in find_key(m, lambda key: key.lower().startswith('test'))]
    assert not hits, f'metric keys on test labels: {hits}'


def test_smoke_probs(r7_run, val_xy):
    for split in ('val', 'test'):
        p = np.load(r7_run / f'probs_{split}.npy')
        assert p.ndim == 3 and p.shape[1:] == (64, 64) and p.shape[0] in (LIMIT, N_SPLIT[split]), p.shape
        assert p.dtype == np.float16 and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
        assert p.astype(np.float32).std() > 0


def test_smoke_val_ap_matches_probs(r7_run, val_xy):
    """recorded val ap_pooled is AP of the saved original-frame maps (first N val tiles when limited)"""
    p = np.load(r7_run / 'probs_val.npy').astype(np.float32)
    y = val_xy[1][:len(p)]
    ap = average_precision_score(y[y != -1] == 1, p[y != -1])
    assert abs(load_json(r7_run / 'metrics.json')['val']['ap_pooled'] - ap) < 2e-3


def test_param_count(r7_run):
    params = load_json(r7_run / 'metrics.json')['params']
    assert 1.5e6 <= params <= 2.5e6, params


def test_paired_seeds_same_order_across_rows(r7_run, r6_run, tmp_path_factory):
    """order_probe: same seed => identical epoch-1 train order and flip draws in every row;
    another seed => a different order"""
    p7 = load_json(r7_run / 'metrics.json')['order_probe']
    p6 = load_json(r6_run / 'metrics.json')['order_probe']
    assert p6 == p7, (p6, p7)
    p7s1 = load_json(_smoke('R7', tmp_path_factory.mktemp('smoke_R7_s1'), seed=1) / 'metrics.json')['order_probe']
    assert p7s1['first_idx'] != p7['first_idx'], 'seed does not change the data order'


def test_run_matrix_resumes_r10a(tmp_path):
    """D-3 queue resume must accept a checkpoint whose config was resolved at run time (R10a advect_c: null ->
    R2's val-selected c)"""
    import shutil
    for d in ('src', 'scripts', 'configs'):
        shutil.copytree(ROOT / d, tmp_path / d, ignore=shutil.ignore_patterns('__pycache__'))
    (tmp_path / 'runs' / 'R2' / 's0').mkdir(parents=True)
    (tmp_path / 'runs' / 'R2' / 's0' / 'metrics.json').write_text('{"config": {"c": 0.5}}')
    res = subprocess.run(
        [
            PY,
            '-c',
            (
                "import json, torch; from src.train import load_config; "
                "from src.evaluate import resolve_advection; "
                "c = resolve_advection(load_config('configs/R10a.yaml')); "
                "import pathlib; pathlib.Path('runs/R10a/s0').mkdir(parents=True); "
                "torch.save(dict(config=c, seed=0, limit=None, epoch=0, complete=False), 'runs/R10a/s0/ckpt.pt')"
            ),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=clean_env(),
    )
    assert res.returncode == 0, res.stderr[-2000:]
    (tmp_path / 'q.txt').write_text('configs/R10a.yaml 0\n')
    res = subprocess.run(['bash', 'scripts/run_matrix.sh', 'q.txt', '--dry-run'], cwd=tmp_path, capture_output=True,
                         text=True, env=clean_env({'NDWS_PYTHON': PY}))
    assert res.returncode == 0 and '--resume' in res.stdout, res.stderr[-2000:]


# ---- D-4: R8 / R9 reuse the R6 checkpoint without training ------------------------------------------

def _reuse(r6_run, tmp_path, *args):
    out = tmp_path / 'reuse'
    res = subprocess.run([PY, '-m', 'src.evaluate', *args, '--seed', '0', '--run', str(r6_run), '--limit', str(LIMIT),
                          '--output', str(out), '--root', str(ROOT)], cwd=ROOT, capture_output=True, text=True,
                         timeout=1800, env={**os.environ, **SMOKE_ENV})
    assert res.returncode == 0, res.stderr[-3000:]
    return out


def _r6_model(r6_run):
    import torch
    from src.train import make_model
    ckpt = torch.load(r6_run / 'ckpt.pt', map_location='cpu', weights_only=False)
    model = make_model(ckpt['config'], 0)
    model.load_state_dict(ckpt['best_model'])
    return model, ckpt


@pytest.mark.parametrize('row,args', [('R8', ['--row', 'R8']), ('R9_K4', ['--row', 'R9', '--tta-k', '4'])])
def test_reuse_rows(r6_run, val_xy, tmp_path, row, args):
    """R8 = R6 weights on wind-aligned inputs; R9_K4 = mean of the R6 model's original-frame predictions at
    0/90/180/270 deg; no optimizer step, val metrics only, test maps written"""
    import torch
    from src.evaluate import predict
    d = _reuse(r6_run, tmp_path, *args) / row / 's0'
    m = load_json(d / 'metrics.json')
    assert m['row'] == row and m['training'] is False and set(VAL_KEYS) <= set(m['val'])
    m.pop('config', None)
    assert not [k for k, _ in find_key(m, lambda key: key.lower().startswith('test'))]
    model, ckpt = _r6_model(r6_run)
    saved = torch.load(d / 'ckpt.pt', map_location='cpu', weights_only=False)
    assert all(torch.equal(saved['best_model'][k], v) for k, v in ckpt['best_model'].items())
    x = val_xy[0][:LIMIT]
    if row == 'R8':
        want = predict(model, x, dict(ckpt['config'], angle_mode='aligned'), 'cpu')
    else:
        want = np.mean([predict(model, x, ckpt['config'], 'cpu', angles=k * np.pi / 2) for k in range(4)], 0)
        # the angle-0 member is the R6 model's own evaluation
        np.testing.assert_allclose(predict(model, x, ckpt['config'], 'cpu', angles=0.),
                                   np.load(r6_run / 'probs_val.npy').astype(np.float32), atol=2e-3)
    for split in ('val', 'test'):
        p = np.load(d / f'probs_{split}.npy')
        assert p.shape == (LIMIT, 64, 64) and p.dtype == np.float16
    np.testing.assert_allclose(np.load(d / 'probs_val.npy').astype(np.float32), want, atol=2e-3)
    assert not np.allclose(want, np.load(r6_run / 'probs_val.npy').astype(np.float32), atol=1e-3)


# ---- architecture rows, parallel runner --------------------------------------------------------

ARCH_ROWS = {'R11': ('film_unet', False), 'R11s': ('film_unet', True), 'R12': ('dualframe_unet', False),
             'R12c': ('dualnorth_unet', False), 'R13': ('p4_unet', False), 'R13n': ('p4_unet_north', False),
             'R5s': ('small_unet', True), 'R12p': ('dualplacebo_unet', False)}


def test_arch_row_configs():
    """north-up input, base recipe untouched (D-020 freeze), each row differs from base only by model and/or
    wind_shuffle"""
    base, rows = _configs()
    assert base['alpha'] == 1 and base['epochs'] == 25 and base['angle_mode'] == 'none'
    assert not base.get('wind_shuffle', False)
    for rid, (model, shuffle) in ARCH_ROWS.items():
        cfg = rows.get(rid)
        assert cfg is not None, f'configs/{rid}.yaml missing'
        res = {**base, **cfg}
        assert res['angle_mode'] == 'none' and res['model'] == model, (rid, res['angle_mode'], res['model'])
        assert bool(res.get('wind_shuffle', False)) is shuffle, rid
        assert set(cfg) - {'row', 'seeds', 'model', 'wind_shuffle', 'angle_mode'} == set(), (rid, cfg)
        assert res.get('seeds') == [0, 1, 2] or set(res.get('seeds', [])) >= {0, 1, 2}, rid


ARCH_LIMIT = 16


@pytest.fixture(scope='module')
def arch_runs(real_data, tmp_path_factory):
    cache = {}

    def get(row):
        if row not in cache:
            cache[row] = _smoke(row, tmp_path_factory.mktemp(f'arch_{row}'), limit=ARCH_LIMIT)
        return cache[row]
    return get


@pytest.mark.parametrize('row', list(ARCH_ROWS))
def test_arch_row_smoke(arch_runs, row):
    d = arch_runs(row)
    for f in ('config.yaml', 'metrics.json', 'probs_val.npy', 'probs_test.npy', 'ckpt.pt'):
        assert (d / f).exists(), f
    m = load_json(d / 'metrics.json')
    assert TOP_KEYS <= set(m) and set(VAL_KEYS) <= set(m['val'])
    assert m['config']['model'] == ARCH_ROWS[row][0] and m['device'] == 'cpu'
    assert 1.5e6 <= m['params'] <= 3.5e6, m['params']
    m.pop('config')
    assert not [k for k, _ in find_key(m, lambda key: key.lower().startswith('test'))]
    p = np.load(d / 'probs_val.npy')
    assert p.shape == (ARCH_LIMIT, 64, 64) and p.dtype == np.float16 and np.isfinite(p).all()
    # paired seeds across the architecture study: same data order and flips as R5s
    assert m['order_probe'] == load_json(arch_runs('R5s') / 'metrics.json')['order_probe']


def _matrix_sandbox(tmp):
    import shutil
    from helpers import make_tiles
    for d in ('src', 'scripts', 'configs'):
        shutil.copytree(ROOT / d, tmp / d, ignore=shutil.ignore_patterns('__pycache__'))
    (tmp / 'data').mkdir()
    for k, split in enumerate(('train', 'val', 'test')):
        x, y = make_tiles(16, seed=k)
        np.savez(tmp / 'data' / f'ndws_{split}.npz', **({'x': x} if split == 'test' else {'x': x, 'y': y}))
    for name, mode in (('smoke_a', 'none'), ('smoke_b', 'random')):
        (tmp / 'configs' / f'{name}.yaml').write_text(f'row: {name}\nangle_mode: {mode}\nepochs: 2\nbatch_size: 2\n')
    (tmp / 'q.txt').write_text('configs/smoke_a.yaml 0\nconfigs/smoke_b.yaml 0\n')
    subprocess.run('git init -q && git add -A && git -c user.email=j@j -c user.name=j commit -qm s', shell=True,
                   cwd=tmp, check=True)
    return tmp


def test_run_matrix_parallel_workers(tmp_path):
    """--workers 2: both queue entries train concurrently (overlapping wall intervals) without lock errors;
    a second invocation skips both completed runs and rewrites nothing"""
    root = _matrix_sandbox(tmp_path)
    env = clean_env({'NDWS_PYTHON': PY, **SMOKE_ENV})
    cmd = ['bash', 'scripts/run_matrix.sh', 'q.txt', '--workers', '2']
    res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=1800, env=env)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    spans = {}
    for row in ('smoke_a', 'smoke_b'):
        d = root / 'runs' / row / 's0'
        m = load_json(d / 'metrics.json')
        assert m['epochs'] == 2 and m['row'] == row
        spans[row] = ((d / 'config.yaml').stat().st_mtime, (d / 'metrics.json').stat().st_mtime)
    (a0, a1), (b0, b1) = spans.values()
    assert a0 < b1 and b0 < a1, f'runs did not overlap: {spans}'
    stamps = {p: p.stat().st_mtime_ns for p in (root / 'runs').rglob('*') if p.is_file() and 'lock' not in p.name}
    res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=600, env=env)
    assert res.returncode == 0, res.stderr[-3000:]
    after = {p: p.stat().st_mtime_ns for p in (root / 'runs').rglob('*') if p.is_file() and 'lock' not in p.name}
    assert after == stamps, 'second invocation re-ran or rewrote completed runs'
