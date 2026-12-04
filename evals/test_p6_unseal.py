"""Publicly verifiable test-unseal authorization, input hashes and scoring invariants."""
import json
import re
import shutil

import pytest

from helpers import (FIN, P6DIR, REF, ROOT, artifact, build_p6_sandbox, data_path, find_key, frozen_rows, git,
                     layout, load_json, once, run_module, sha256)

DECISIONS = ROOT / 'docs' / 'DECISIONS.md'
TEST = P6DIR / 'final' / 'test.json'


@once
def _line():
    lines = [l for l in DECISIONS.read_text().splitlines() if l.startswith('TEST-UNSEAL:')]
    if not lines:
        pytest.skip('waits for U-2: MAIN docs/DECISIONS.md has no TEST-UNSEAL line')
    return lines


def _manifest_hash():
    match = re.search(r'manifest sha256 ([0-9a-f]{64})', _line()[0])
    assert match, 'authorization must identify the inference manifest'
    return match.group(1)


def _doc():
    _line()
    return load_json(artifact(TEST))


def test_e45_one_unseal_line_after_a_freeze_entry():
    lines = _line()
    assert len(lines) == 1, f'{len(lines)} TEST-UNSEAL lines'
    line = lines[0]
    assert 'P6-TEST-ROWS-v2' in line and 'rows=' not in line
    assert re.search(r'contract sha256 [0-9a-f]{64}', line), line
    manifest = P6DIR / 'final' / 'infer_manifest.json'
    assert _manifest_hash() == load_json(manifest).get('meta', {}).get('original_manifest_sha256', sha256(manifest))


def test_e45_frozen_code_and_inputs():
    _doc()
    man = P6DIR / 'final' / 'infer_manifest.json'
    assert _manifest_hash() == load_json(man).get('meta', {}).get('original_manifest_sha256', sha256(man))
    m, ref = load_json(man), load_json(REF)
    paths = [ROOT / e['probs_test']['path'] for e in m['models'].values()]
    paths += [ROOT / k for k in m['existing']]
    paths += [ROOT / d / f for d in FIN for f in ref['members'][d]['files']]
    for path in paths:
        artifact(path)
    bad = [
        e['probs_test']['path']
        for e in m['models'].values()
        if sha256(ROOT / e['probs_test']['path']) != e['probs_test']['sha256']
    ]
    bad += [k for k, h in m['existing'].items() if sha256(ROOT / k) != h]
    bad += [f'{d}/{f}' for d in FIN for f, h in ref['members'][d]['files'].items() if sha256(ROOT / d / f) != h]
    assert not bad, f'changed since the freeze: {bad}'


def test_e45_frozen_rows_and_thresholds():
    doc, val = _doc(), load_json(artifact(P6DIR / 'final' / 'val.json'))
    frozen, contrasts = frozen_rows()
    frames, cons, subsets = layout(doc)
    assert (
        frames == frozen and cons == contrasts and subsets == {'test'}
    ), 'test.json rows, variants, crops or contrasts are not P6-TEST-ROWS-v2'
    meta = doc['meta']
    assert (
        meta['split'] == 'test'
        and meta['n_tiles'] == 1689
        and meta['list'] == 'P6-TEST-ROWS-v2'
        and meta['unseal_line'] == _line()[0]
    )
    bad = [
        f'{f}/{row}/{variant}'
        for f in ('F64', 'W48')
        for row, vs in doc['frames'][f].items()
        for variant, cell in vs.items()
        if cell['test']['thr'] != val['frames'][f][row][variant]['confirm']['thr']
    ]
    assert not bad, f'thresholds differ from val.json: {bad[:10]}'
    out = [
        f'{f}/{row}/{variant}'
        for f in ('F64', 'W48')
        for row, vs in doc['frames'][f].items()
        for variant, cell in vs.items()
        if 'ap_lo' in cell['test'] and not cell['test']['ap_lo'] <= cell['test']['band_ap'] <= cell['test']['ap_hi']
    ]
    out += [k for k, c in doc['contrasts'].items() if not c['test']['lo'] <= c['test']['delta'] <= c['test']['hi']]
    assert not out, f'point estimate outside its interval: {out}'
    need = [
        f'{f}/{row}'
        for f in ('F64', 'W48')
        for row, vs in doc['frames'][f].items()
        if (row.endswith('_ens') or row.startswith('B_')) and any('ap_lo' not in cell['test'] for cell in vs.values())
    ]
    assert not need, f'ensemble / rule rows without an interval: {need}'


def test_e45_rerun_is_byte_identical(tmp_path):
    """Rerun the gated scorer into a temporary directory to prove determinism."""
    doc = _doc()
    before = (TEST.stat().st_mtime_ns, sha256(TEST))
    root, _ = build_p6_sandbox(tmp_path / 'root')
    shutil.copyfile(data_path('test'), root / 'data' / 'ndws_test.npz')
    (root / 'docs' / 'DECISIONS.md').write_text(DECISIONS.read_text())
    res = run_module(
        'scripts.p6_final', ['--root', str(root), '--split', 'test', '--out', str(tmp_path)], cwd=ROOT, timeout=1800
    )
    assert res.returncode == 0, res.stderr[-3000:]
    again = load_json(tmp_path / 'test.json')
    assert (TEST.stat().st_mtime_ns, sha256(TEST)) == before, 'the rerun touched the committed test.json'
    for part in ('frames', 'contrasts'):
        assert json.dumps(doc[part], sort_keys=True) == json.dumps(
            again[part], sort_keys=True
        ), f'rerun differs from test.json in `{part}`'


def test_e45_scored_nowhere_else():
    _line()
    rel = 'reports/p6/final/test.json'
    assert not list((ROOT / 'reports' / 'matrix' / 'tables').glob('test.*')), 'legacy make_tables test output exists'
    hits = []
    for f in git('ls-files', 'reports', 'climb').split('\n'):
        if f.endswith('.json') and f != rel and (ROOT / f).exists():
            hits += [f for path, v in find_key(load_json(ROOT / f), lambda k: k == 'split') if v == 'test']
    assert not hits, f'tracked JSON with test-split metrics besides test.json: {sorted(set(hits))}'


def test_e45_plausibility_report():
    """reported, not failing: test against val_confirm for the ensembles and the rules"""
    doc, val = _doc(), load_json(artifact(P6DIR / 'final' / 'val.json'))
    print()
    for frame, row, limit in (
        ('F64', 'bandhv_ens', 0.06),
        ('W48', 'cr25_A_ens', 0.06),
        ('F64', 'R5_ens', 0.06),
        ('F64', 'B_dist', 0.03),
        ('F64', 'B_downwind', 0.03),
        ('F64', 'B_downwind_upslope', 0.03),
    ):
        t, v = (
            doc['frames'][frame][row]['centre']['test']['band_ap'],
            val['frames'][frame][row]['centre']['confirm']['band_ap'],
        )
        print(
            f'{frame} {row:20s} test {t:.4f}  val_confirm {v:.4f}  diff'
            f' {t - v:+.4f}{"   FLAG" if abs(t - v) >= limit else ""}'
        )
