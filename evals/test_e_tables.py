"""E-tables (B-2): scripts/make_tables.py on a synthetic sandbox repo (runs R1, R5, R6, R7 with R7 clearly
better than R6). make_tables is run as `python -m scripts.make_tables [--split test]` with cwd = sandbox root
and must default to runs/, data/ and docs/ under that root."""
import re

import pytest

from helpers import ROOT, build_sandbox, md_tables, run_module


def _row(rows, rid):
    pat = re.compile(rf'^\W*{rid}(?![0-9A-Za-z])')
    hits = [r for k, r in rows.items() if pat.match(k)]
    assert len(hits) == 1, (rid, list(rows))
    return hits[0]


def _numbers(cell):
    return [float(v) for v in re.findall(r'[-+−]?\d*\.?\d+(?:e[-+]?\d+)?', cell.replace('−', '-'))]


def _outputs(root, res, before):
    """stdout plus every new .md/.tex file make_tables wrote"""
    new = [p for p in root.rglob('*') if p.is_file() and p not in before and p.suffix in ('.md', '.tex')]
    return res.stdout + '\n' + '\n'.join(p.read_text() for p in new)


def _run(tmp, split=None, **kw):
    assert (ROOT / 'scripts' / 'make_tables.py').exists(), 'scripts/make_tables.py missing'
    root = build_sandbox(tmp, **kw)
    before = set(root.rglob('*'))
    res = run_module('scripts.make_tables', ['--split', split] if split else [], cwd=root)
    return root, res, _outputs(root, res, before)


def _check_table(text):
    tables = [t for t in md_tables(text) if any(re.search(r'(Δ|delta)', h, re.I) for h in t[0])]
    assert tables, f'no markdown table with a delta column:\n{text[-3000:]}'
    head, rows = tables[0]
    col = [i for i, h in enumerate(head) if re.search(r'(Δ|delta).*R6', h, re.I)]
    assert col, f'no "delta vs R6" column in header {head}'
    col = col[0]
    for rid in ('R1', 'R5', 'R6', 'R7'):
        _row(rows, rid)
    r7, r6 = _row(rows, 'R7'), _row(rows, 'R6')
    assert _numbers(r7[col]) and _numbers(r7[col])[0] > 0, r7      # R7 better than R6
    assert all(v == 0 for v in _numbers(r6[col])), r6             # R6 is the reference
    assert '±' in ' '.join(r7) or '+-' in ' '.join(r7), r7        # seed mean ± std


def test_val_table(tmp_path):
    # no test npz in this sandbox: the val path must never need test data
    root, res, text = _run(tmp_path, with_test_data=False)
    assert res.returncode == 0, res.stderr[-3000:]
    _check_table(text)


def test_val_table_latex(tmp_path):
    root, res, text = _run(tmp_path, with_test_data=False)
    assert res.returncode == 0, res.stderr[-3000:]
    assert '\\begin{tabular' in text, 'no LaTeX tabular in stdout or written .tex files'


def test_test_table_after_unseal(tmp_path):
    root, res, text = _run(tmp_path, split='test', unseal=True)
    assert res.returncode == 0, res.stderr[-3000:]
    _check_table(text)


# ---- Pre-registered three-tier rule and Holm on runs with known effects ---------------------------

import json  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from helpers import bearing_offset, disk, make_tiles  # noqa: E402

N_STAT = 60


def _world():
    """60 val tiles in 20 fire groups of 3: prev fire at the centre, 2/3 of tiles grow a blob of random radius
    7 px away at a random bearing, 1% unknown labels; wind speed random so a third of tiles are windy"""
    rng = np.random.default_rng(11)
    prev = np.zeros((N_STAT, 64, 64), np.int8)
    y = np.zeros((N_STAT, 64, 64), np.int8)
    for i in range(N_STAT):
        c = (31.5 + rng.uniform(-3, 3), 31.5 + rng.uniform(-3, 3))
        prev[i][disk(c, 3)] = 1
        y[i][prev[i] == 1] = 1
        if i % 3:
            y[i][disk(bearing_offset(rng.uniform(0, 2 * np.pi), 7, c), rng.uniform(1.8, 4.5))] = 1
    y[(rng.random(y.shape) < 0.01) & (y == 0)] = -1
    x, _ = make_tiles(N_STAT, prev=prev, y=y, seed=12)
    return x, y


def _logits(y, signal, seed):
    return signal * (y == 1) + np.random.default_rng(seed).normal(size=y.shape) - 3


def _sig(z):
    return (1 / (1 + np.exp(-z))).astype(np.float32)


def _stats_run(tmp, probs):
    """probs: {row: [p_seed0..p_seed4]} -> make_tables val.json"""
    x, y = _world()
    root = tmp / 'root'
    (root / 'data' / 'splits').mkdir(parents=True)
    np.savez(root / 'data' / 'ndws_val.npz', x=x, y=y)
    (root / 'data' / 'splits' / 'groups_val.json').write_text(json.dumps([i // 3 for i in range(N_STAT)]))
    for row, ps in probs.items():
        for s, p in enumerate(ps):
            d = root / 'runs' / row / f's{s}'
            d.mkdir(parents=True)
            np.save(d / 'probs_val.npy', p)
            (d / 'metrics.json').write_text(json.dumps({'row': row, 'seed': s, 'config': {'model': 'small_unet'},
                                                        'val': {}}))
    from scripts.make_tables import make_tables     # in-process: the CLI is covered by the tests above
    make_tables(root=root, out_dir=tmp / 'out', B=200, n_perm=5)
    return json.loads((tmp / 'out' / 'val.json').read_text()), y


def _plan_tier(a, b):
    """Independent adoption rule: a = R7-R6, b = R7-R7b comparison dicts."""
    def conf(c):
        return c['delta'] >= 0.010 and all(v > 0 for v in c['per_seed'].values()) and c['lo'] > 0
    if conf(a) and conf(b):
        return 'confirmed'
    pos = sum(v > 0 for v in a['per_seed'].values())
    if a['delta'] > 0 and a['lo'] > 0 and (pos >= 4 or (a['delta'] >= 0.010 and pos == 4)) and b['lo'] > 0:
        return 'suggestive'
    return 'null'


def _scenario(name, y):
    base = [_logits(y, 1.0, 100 + s) for s in range(5)]
    r6 = [_sig(z) for z in base]
    if name == 'confirmed':
        r7 = [_sig(_logits(y, 2.0, 200 + s)) for s in range(5)]
        return {'R6': r6, 'R7': r7, 'R7b': [p.copy() for p in r6]}
    if name == 'suggestive':      # one seed flips against both controls
        r7 = [_sig(_logits(y, 2.0 if s < 4 else 0.6, 200 + s)) for s in range(5)]
        return {'R6': r6, 'R7': r7, 'R7b': [p.copy() for p in r6]}
    if name == 'placebo_equal':   # beats R6 but is indistinguishable from the placebo
        r7 = [_sig(_logits(y, 2.0, 200 + s)) for s in range(5)]
        return {'R6': r6, 'R7': r7, 'R7b': [p.copy() for p in r7]}
    return {'R6': r6, 'R7': [p.copy() for p in r6], 'R7b': [p.copy() for p in r6]}


@pytest.mark.parametrize('name', ['confirmed', 'suggestive', 'placebo_equal', 'null'])
def test_primary_tiers(tmp_path, name):
    _, y = _world()
    out, _ = _stats_run(tmp_path, _scenario(name, y))
    a, b = out['comparisons']['R7']['R6'], out['comparisons']['R7']['R7b']
    assert sorted(map(int, a['per_seed'])) == [0, 1, 2, 3, 4]
    probs = _scenario(name, y)
    m = y != -1
    for s in range(5):     # per-seed deltas are exact sklearn AP differences
        want = (average_precision_score(y[m] == 1, probs['R7'][s][m])
                - average_precision_score(y[m] == 1, probs['R6'][s][m]))
        assert abs(a['per_seed'][str(s)] - want) < 1e-6, (s, a['per_seed'], want)
    assert abs(a['delta'] - np.mean(list(a['per_seed'].values()))) < 1e-9
    assert out['verdict']['tier'] == _plan_tier(a, b) == name.replace('placebo_equal', 'null'), (
        out['verdict'], a, b)


def test_secondaries_holm(tmp_path):
    """R7 = R6 shifted by a per-tile logit offset that grows with the tile's new-fire share on windy growing
    tiles: within-tile rankings (DAE top-k) are unchanged, pooled new-fire AP improves -> S1 rejected,
    S2 not; Holm step-down with adjusted p-values and 97.5%/95% intervals."""
    x, y = _world()
    prev = x[:, 11]
    speed = x[:, 8].astype(np.float64).mean((1, 2))
    windy = speed >= np.quantile(speed, 2 / 3)
    share = ((y == 1) & (prev == 0)).sum((1, 2)) / 400.
    offset = np.where(windy, 6 * share, 0.)[:, None, None]
    base = [_logits(y, 1.0, 100 + s) for s in range(5)]
    probs = {'R6': [_sig(z) for z in base], 'R7': [_sig(z + offset) for z in base]}
    probs['R7b'] = [p.copy() for p in probs['R6']]
    out, _ = _stats_run(tmp_path, probs)
    s1, s2 = out['secondaries']['S1'], out['secondaries']['S2']
    assert s1['delta'] > 0 and s1['p'] < 0.025, s1
    assert s2['p'] > 0.05, s2
    order = sorted((s1, s2), key=lambda c: c['p'])
    adj, rej, prev_adj = [], True, 0.
    for k, c in enumerate(order):
        prev_adj = max(prev_adj, min(1., (2 - k) * c['p']))
        rej = rej and c['p'] <= 0.05 / (2 - k)
        adj.append((prev_adj, rej, 1 - 0.05 / (2 - k)))
    for c, (hp, r, lvl) in zip(order, adj):
        assert abs(c['holm_p'] - hp) < 1e-12 and c['reject'] == r and abs(c['ci_level'] - lvl) < 1e-12, c
    assert s1['reject'] is True and s2['reject'] is False
    # Only the two secondary contrasts carry p-values.
    for row in out['comparisons'].values():
        for c in row.values():
            assert 'p' not in c, c


# ---- B-6: exploratory architecture and quick-win blocks --------------------------------
# interface (sent to B): val.json keeps `rows[row]` and `comparisons[row][reference]` as today and adds
# references R5 and each row's control: R11-R11s, R12-R12p, R13n-R13, R5-R5s (plus R12-R12c). every such cell,
# and every arch / quick-win row, has tag 'exploratory'; *_temp rows are scored on metrics.json
# `evaluation_indices` (val_confirm) only.

ARCH_SIGNAL = {'R5': 1.5, 'R5s': 1.5, 'R11': 2.5, 'R11s': 1.0, 'R12': 1.5, 'R12p': 1.5, 'R12c': 1.5,
               'R13': 1.5, 'R13n': 0.8}
CONTROLS = {'R11': 'R11s', 'R12': 'R12p', 'R13n': 'R13', 'R5': 'R5s'}


def _arch_world(tmp):
    x, y = _world()
    root = tmp / 'root'
    (root / 'data' / 'splits').mkdir(parents=True)
    np.savez(root / 'data' / 'ndws_val.npz', x=x, y=y)
    (root / 'data' / 'splits' / 'groups_val.json').write_text(json.dumps([i // 3 for i in range(N_STAT)]))
    confirm = [i for i in range(N_STAT) if (i // 3) % 2 == 1]
    probs = {}

    def put(row, seed, p, **extra):
        d = root / 'runs' / row / f's{seed}'
        d.mkdir(parents=True)
        np.save(d / 'probs_val.npy', p.astype(np.float16))
        (d / 'metrics.json').write_text(json.dumps({'row': row, 'seed': seed, 'config': {'model': 'small_unet'},
                                                    'val': {}, **extra}))
        probs[(row, seed)] = p.astype(np.float16).astype(np.float32)
    for row, sig in ARCH_SIGNAL.items():
        for s in range(3):
            # identical controls where the effect is zero (same seed noise), different noise elsewhere
            noise = 100 + s if row in ('R5', 'R5s', 'R12', 'R12p', 'R12c', 'R13') else 300 + 10 * len(row) + s
            put(row, s, _sig(_logits(y, sig, noise)))
    for row in ('R2b', 'R2s', 'R5_rot90', 'R5_tta', 'R5_ens'):
        put(row, 0, _sig(_logits(y, 1.2, 700 + len(row))))
    # temperature row: full-val map whose val_confirm half is much better than the rest
    z = _logits(y, 0.3, 900)
    z[confirm] = _logits(y[confirm], 3.0, 901)
    # threshold comes from val_search (quickwins); make_tables must not re-tune it on val_confirm
    put('R5_temp', 0, _sig(z), metric_split='val_confirm', evaluation_indices=confirm)
    rec = root / 'runs' / 'R5_temp' / 's0' / 'metrics.json'
    rec.write_text(json.dumps({**json.loads(rec.read_text()), 'val': {'thr': 0.5}}))
    from scripts.make_tables import make_tables
    make_tables(root=root, out_dir=tmp / 'out', B=300, n_perm=5)
    out = json.loads((tmp / 'out' / 'val.json').read_text())
    text = '\n'.join(p.read_text() for p in (tmp / 'out').glob('*.md'))
    return out, text, y, probs, confirm


@pytest.fixture(scope='module')
def arch_tables(tmp_path_factory):
    return _arch_world(tmp_path_factory.mktemp('b6'))


def _ap(y, p, idx=None):
    if idx is not None:
        y, p = y[idx], p[idx]
    m = y != -1
    return average_precision_score(y[m] == 1, p[m])


def test_arch_contrasts(arch_tables):
    out, _, y, probs, _ = arch_tables
    comps = out['comparisons']
    # B-6 spec: each arch row vs R5 and vs its control (R12c is itself compared with R5)
    for row, ref in [*CONTROLS.items(), *((r, 'R5') for r in ARCH_SIGNAL if r != 'R5')]:
        c = comps.get(row, {}).get(ref)
        assert c is not None, f'missing contrast {row} - {ref}'
        assert c['tag'] == 'exploratory' and 'p' not in c, (row, ref, c.get('tag'))
        assert sorted(map(int, c['per_seed'])) == [0, 1, 2], (row, ref)
        for s in range(3):
            want = _ap(y, probs[(row, s)]) - _ap(y, probs[(ref, s)])
            assert abs(c['per_seed'][str(s)] - want) < 1e-6, (row, ref, s)
        assert abs(c['delta'] - np.mean(list(c['per_seed'].values()))) < 1e-9
    # known effects
    assert comps['R11']['R11s']['lo'] > 0, comps['R11']['R11s']
    assert comps['R13n']['R13']['hi'] < 0, comps['R13n']['R13']
    for row, ref in (('R12', 'R12p'), ('R5', 'R5s')):
        c = comps[row][ref]
        assert c['delta'] == 0 and c['lo'] <= 0 <= c['hi'], (row, ref, c)


def test_arch_and_quick_rows_exploratory(arch_tables):
    out, text, _, _, _ = arch_tables
    for row in [*ARCH_SIGNAL, 'R2b', 'R2s', 'R5_rot90', 'R5_tta', 'R5_ens', 'R5_temp']:
        assert out['rows'][row]['tag'] == 'exploratory', row
    assert 'designed after seed-0 results' in text, 'tables must disclose post-selection architecture exploration'
    assert out['verdict']['tier'] is None, 'arch rows must not feed the primary verdict'
    assert not out['secondaries'], 'no secondaries without R6/R7'


def test_temp_rows_scored_on_val_confirm(arch_tables):
    out, _, y, probs, confirm = arch_tables
    got = out['rows']['R5_temp']['metrics']['ap_pooled']['mean']
    want, full = _ap(y, probs[('R5_temp', 0)], confirm), _ap(y, probs[('R5_temp', 0)])
    assert want - full > 0.05
    assert abs(got - want) < 1e-6, f'R5_temp scored on full val ({full:.4f}) instead of val_confirm ({want:.4f}): {got}'
