"""Audit outputs, fire groups and validation halves.
all checks need the real data (outputs are derived from it) and skip when data/ndws_*.npz is absent."""
import json
import re
from collections import Counter

import numpy as np
import pytest

from helpers import N_SPLIT, ROOT, load_json

AUDIT = ROOT / 'reports' / 'audit'
SPLITS = ROOT / 'data' / 'splits'


def _audit_json(aid):
    pat = re.compile(rf'(^|[^a-z0-9]){aid}([^0-9]|$)', re.I)
    files = [p for p in sorted(AUDIT.glob('*.json')) if pat.search(p.stem)]
    assert files, f'no reports/audit/*{aid}*.json'
    return [load_json(p) for p in files]


def _numbers(obj):
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [obj]
    if isinstance(obj, dict):
        obj = list(obj.values())
    return [v for o in obj for v in _numbers(o)] if isinstance(obj, list) else []


def _keys(obj):
    return json.dumps(obj).lower()


@pytest.mark.parametrize('aid,needles', [
    ('a1', ('perm', 'tercile')),      # permutation null; per wind-speed tercile
    ('a3', ('size', 'transitive')),   # group sizes + transitive-component finding (D-016)
    ('a4', ('circ',)),                # within-tile circular std of th
    ('a5', ()),                       # % fire px lost by the 45-px inscribed crop
    ('a6', ('val', 'train')),         # per-split stats table
])
def test_audit_reports(real_data, aid, needles):
    docs = _audit_json(aid)
    text = ' '.join(_keys(d) for d in docs)
    assert all(_numbers(d) for d in docs), f'{aid}: json without numbers'
    for n in needles:
        assert n in text, f'{aid}: expected "{n}" in the report keys'
    if aid == 'a5':
        assert any(0 <= v <= 100 for d in docs for v in _numbers(d))


@pytest.mark.parametrize('split', list(N_SPLIT))
def test_groups_cover_every_tile(real_data, split):
    """D-016: one group id per tile, >= 200 groups per split"""
    g = load_json(SPLITS / f'groups_{split}.json')
    assert isinstance(g, list) and len(g) == N_SPLIT[split], (type(g), len(g))
    assert all(isinstance(v, (int, str)) and not isinstance(v, bool) for v in g)
    assert len(set(g)) >= 200, f'only {len(set(g))} groups'


def _match(a, b, max_shift=16, tol=1.0, min_std=5.0):
    """D-011 relation at shifts <= max_shift px: mean |delta elevation| <= tol m on the overlap (>= 56% of
    the tile at 16 px) with overlap elevation std >= min_std m; identical rasters (exact-hash stage) always match"""
    if np.array_equal(a, b):
        return True
    for dr in range(-max_shift, max_shift + 1):
        for dc in range(-max_shift, max_shift + 1):
            pa = a[max(dr, 0):64 + min(dr, 0), max(dc, 0):64 + min(dc, 0)]
            pb = b[max(-dr, 0):64 + min(-dr, 0), max(-dc, 0):64 + min(-dc, 0)]
            if np.abs(pa - pb).mean() <= tol and pa.std() >= min_std:
                return True
    return False


@pytest.fixture(scope='module')
def global_groups(real_data):
    """group ids are global across splits (a val tile's leader may be a train tile): concatenate
    elevation (inputs only) and ids over train, val, test"""
    els, ids, where = [], [], []
    for s in N_SPLIT:
        with np.load(real_data[s]) as d:
            els.append(d['x'][:, 0].astype(np.float32))
        g = load_json(SPLITS / f'groups_{s}.json')
        ids += g
        where += [(s, i) for i in range(len(g))]
    return np.concatenate(els), np.asarray(ids, dtype=object), where


@pytest.mark.parametrize('split', ['val', 'test'])
def test_groups_are_leader_bounded(global_groups, split):
    """D-016 leader clustering: every member of a group matches its leader within 16 px, so each member has at
    least one group-mate (any split) it matches under the D-011 relation. checked on 40 random multi-tile
    groups that have members in `split`"""
    el, ids, where = global_groups
    local = {ids[k] for k, (s, _) in enumerate(where) if s == split}
    counts = Counter(ids.tolist())
    multi = sorted((k for k in local if counts[k] > 1), key=str)
    bad = []
    for k in np.random.default_rng(0).permutation(np.asarray(multi, dtype=object))[:40]:
        members = np.flatnonzero(ids == k)
        for i in members:
            if not any(_match(el[i], el[j]) for j in members if j != i):
                bad.append((k, where[i]))
    assert not bad, f'tiles matching no group-mate within 16 px: {bad[:10]}'


def test_val_halves_partition(real_data):
    h = load_json(SPLITS / 'val_halves.json')
    a, b = h['val_search'], h['val_confirm']
    n = N_SPLIT['val']
    assert not set(a) & set(b) and sorted(a + b) == list(range(n))
    assert 0.48 * n <= len(a) <= 0.52 * n, len(a)       # D-016: 50 +- 2 %
    g = load_json(SPLITS / 'groups_val.json')
    split_groups = {g[i] for i in a} & {g[i] for i in b}
    assert not split_groups, f'{len(split_groups)} fire groups split across halves'
