"""Test-label readers require repository authorization, even with external data symlinks.
Sandboxes hold synthetic labels or no labels; no real test labels are read here."""
import ast
import json
import re
import runpy
import sys

import numpy as np
import pytest

from helpers import FIN, P6DIR, ROOT, artifact, build_p6_sandbox, load_json, make_tiles, pinned, run_module, tree_state

OPENS_TEST = re.compile(
    r"""ndws_test|ndws_\{|ndws_%|ndws_['"]\s*\+|load_split"""
)  # literal or split-formatted npz path
Y_ACCESS = re.compile(r"""\[\s*['"]y['"]\s*\]|\.y\b|\.get\(\s*['"]y['"]""")
FINAL = ['--split', 'test']


def _mini(tmp, unseal):
    """the smallest root the gate can independent: a labelled synthetic test npz and its own DECISIONS.md"""
    (tmp / 'docs').mkdir(parents=True)
    (tmp / 'docs' / 'DECISIONS.md').write_text(
        '# DECISIONS\n' + ('\nTEST-UNSEAL: independent sandbox, synthetic data only\n' if unseal else '')
    )
    (tmp / 'data').mkdir()
    x, y = make_tiles(8, seed=3)
    np.savez(tmp / 'data' / 'ndws_test.npz', x=x, y=y)
    return tmp


def _files(*roots):
    return {str(p) for r in roots for p in r.rglob('*') if '__pycache__' not in p.parts}


def _refused(res, what):
    out = res.stdout + res.stderr
    assert res.returncode != 0, f'{what}: p6_final --split test ran'
    assert 'TEST-UNSEAL' in out, f'{what}: the refusal must name the TEST-UNSEAL gate:\n{out[-2000:]}'


def test_e40_static_only_the_scorer_can_read_test_labels():
    artifact(ROOT / 'scripts' / 'p6_final.py')
    artifact(ROOT / 'scripts' / 'p6_infer.py')
    texts = {
        p.name: p.read_text() for p in [artifact(ROOT / 'src' / 'p6.py')] + sorted((ROOT / 'scripts').glob('p6_*.py'))
    }
    both = sorted(n for n, t in texts.items() if OPENS_TEST.search(t) and Y_ACCESS.search(t))
    assert both == ['p6_bandhv_allpix.py', 'p6_final.py'], f'unexpected test-label readers: {both}'
    hit = Y_ACCESS.search(texts['p6_infer.py'])
    assert not hit, f'scripts/p6_infer.py accesses a label key: {hit.group(0)!r}'


def test_auxiliary_allpix_refuses_sealed_data(tmp_path):
    root = _mini(tmp_path / 'sealed', False)
    res = run_module('scripts.p6_bandhv_allpix', ['--root', str(root)], cwd=ROOT, timeout=60)
    _refused(res, 'auxiliary ALLPIX scorer')


def test_e40_legacy_static_check_with_the_scorer_allowed():
    """E-firewall's static check with p6_final.py on its allow-list and nothing else: no P6 file may show up.
    The input-only regex waiver holds the two pre-P6 files (src/baselines.py, scripts/filter_spotting.py: `ndws_test`
    next to a `['y']` of train / val, test inputs only) and must never hold a P6 file"""
    artifact(ROOT / 'scripts' / 'p6_final.py')
    import test_e_firewall as legacy
    assert legacy.ALLOWED == {ROOT / 'scripts' / f for f in ('make_tables.py', 'convert_data.py', 'p6_final.py')}
    assert legacy.INPUT_ONLY == {ROOT / 'src' / 'baselines.py', ROOT / 'scripts' / 'filter_spotting.py'}
    hits = []
    for p in legacy._py_files():
        text = p.read_text()
        if (
            p not in legacy.INPUT_ONLY and 'ndws_test' in text and legacy.Y_ACCESS.search(text)
        ) or legacy._test_label_loads(ast.parse(text)):
            hits.append(str(p.relative_to(ROOT)))
    p6 = [h for h in hits if h == 'src/p6.py' or h.startswith('scripts/p6_')]
    assert not p6, f'the legacy static check flags P6 files: {p6}'
    print(f'\nlegacy static check, non-P6 hits (E-firewall): {hits}')


def test_e40_infer_runs_without_labels(tmp_path):
    """real test inputs, an npz with no `y` key at all, 16 tiles on CPU; maps and manifest land in tmp only"""
    pinned()
    artifact(ROOT / 'scripts' / 'p6_infer.py')
    root, _ = build_p6_sandbox(tmp_path / 'root', y_test=None)
    probs, out = tmp_path / 'probs', tmp_path / 'out'
    before = tree_state('reports', 'climb/runs')
    res = run_module(
        'scripts.p6_infer',
        ['--split', 'test', '--root', str(root), '--tiles', '16', '--probs-dir', str(probs), '--out', str(out)],
        cwd=ROOT,
        timeout=900,
        env={'NDWS_DEVICE': 'cpu'},
    )
    assert res.returncode == 0, f'p6_infer failed on a label-free test npz:\n{res.stderr[-3000:]}'
    assert tree_state('reports', 'climb/runs') == before, 'the sandbox run wrote into MAIN reports/ or climb/runs/'
    for d in FIN:
        name = d.rsplit('/', 1)[-1]
        p = np.load(artifact(probs / name / 'probs_test.npy'))
        assert (
            p.shape == ((16, 48, 48) if 'cr25' in name else (16, 64, 64)) and p.dtype == np.float16
        ), f'{name}: {p.shape} {p.dtype}'
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    man = load_json(artifact(out / 'infer_manifest.json'))
    assert len(man['models']) == 10
    artifact(out / 'test_windows.json')


def test_e40_sealed_root_refuses(tmp_path):
    artifact(ROOT / 'scripts' / 'p6_final.py')
    root = _mini(tmp_path / 'sealed', unseal=False)
    before, main = _files(root), tree_state('reports')
    _refused(run_module('scripts.p6_final', FINAL + ['--root', str(root)], cwd=ROOT), 'sealed root')
    assert _files(root) == before, f'files written before refusing: {sorted(_files(root) - before)}'
    assert tree_state('reports') == main, 'the refused run wrote under MAIN reports/'


@pytest.mark.parametrize('kind', ['file', 'dir'])
def test_e40_external_data_uses_repo_authorization(tmp_path, monkeypatch, kind):
    """Repository authorization permits external data, but never bypasses the map manifest."""
    from scripts import p6_final

    external = _mini(tmp_path/'external', unseal=False)
    scratch = tmp_path/'repo'
    (scratch/'docs').mkdir(parents=True)
    decisions = scratch/'docs'/'DECISIONS.md'
    decisions.write_text('TEST-UNSEAL: synthetic data only\n')
    if kind == 'file':
        (scratch/'data').mkdir()
        (scratch/'data'/'ndws_test.npz').symlink_to(external/'data'/'ndws_test.npz')
    else:
        (scratch/'data').symlink_to(external/'data', target_is_directory=True)
    manifest = scratch/'reports'/'p6'/'final'/'infer_manifest.json'
    manifest.parent.mkdir(parents=True)
    map_path = 'runs/R5/s0/probs_test.npy'
    (scratch/map_path).parent.mkdir(parents=True)
    (scratch/map_path).write_bytes(b'synthetic map')
    manifest.write_text(json.dumps(dict(models={}, existing={map_path: '0'*64})))
    monkeypatch.setattr(sys, 'argv', ['p6_final', *FINAL, '--root', str(scratch)])
    monkeypatch.setattr(p6_final, 'needed', lambda *args: [map_path])

    def no_labels(*args, **kwargs):
        pytest.fail('labels loaded before manifest verification')

    monkeypatch.setattr(p6_final, 'load', no_labels)
    with pytest.raises(SystemExit, match=f'manifest sha256 mismatch: {map_path}'):
        p6_final.main()
    decisions.write_text('# Sealed\n')
    with pytest.raises(SystemExit, match='TEST-UNSEAL'):
        p6_final.main()


@pytest.mark.parametrize('kind', ['file', 'dir'])
def test_auxiliary_allpix_external_data_uses_repo_authorization(tmp_path, monkeypatch, kind):
    external = _mini(tmp_path/'external', unseal=False)
    root = tmp_path/'repo'
    (root/'docs').mkdir(parents=True)
    decisions = root/'docs'/'DECISIONS.md'
    decisions.write_text('TEST-UNSEAL: synthetic data only\n')
    if kind == 'file':
        (root/'data').mkdir()
        (root/'data'/'ndws_test.npz').symlink_to(external/'data'/'ndws_test.npz')
    else:
        (root/'data').symlink_to(external/'data', target_is_directory=True)
    monkeypatch.setattr(sys, 'argv', ['p6_bandhv_allpix', '--root', str(root)])

    def stop_before_labels(*args, **kwargs):
        raise RuntimeError('authorized; labels not read')

    monkeypatch.setattr(np, 'load', stop_before_labels)
    with pytest.raises(RuntimeError, match='authorized; labels not read'):
        runpy.run_module('scripts.p6_bandhv_allpix', run_name='__main__')
    decisions.write_text('# Sealed\n')
    with pytest.raises(SystemExit, match='TEST-UNSEAL'):
        runpy.run_module('scripts.p6_bandhv_allpix', run_name='__main__')


def test_e40_no_environment_variable_for_paths(tmp_path):
    text = artifact(ROOT / 'scripts' / 'p6_final.py').read_text()
    assert not re.search(r'environ|getenv', text), 'scripts/p6_final.py reads the environment'
    sealed, decoy = _mini(tmp_path / 'sealed', unseal=False), _mini(tmp_path / 'decoy', unseal=True)
    before = _files(sealed, decoy)
    for var in ('NDWS_ROOT', 'NDWS_SEALED'):
        res = run_module('scripts.p6_final', FINAL + ['--root', str(sealed)], cwd=ROOT, env={var: str(decoy)})
        _refused(res, f'sealed --root with {var} pointing at an unsealed decoy')
    assert _files(sealed, decoy) == before


def test_e40_manifest_mismatch_stops_before_labels(tmp_path):
    """one wrong sha256 in the manifest: exit that names the map, before labels are loaded. The sandbox test npz
    has no `y` key, so a scorer that loads labels first dies with a KeyError instead"""
    pinned()
    artifact(ROOT / 'scripts' / 'p6_final.py')
    artifact(P6DIR / 'final' / 'infer_manifest.json')
    root, _ = build_p6_sandbox(tmp_path / 'root', y_test=None)
    path = root / 'reports' / 'p6' / 'final' / 'infer_manifest.json'
    good = path.read_text()
    man = load_json(path)
    member = sorted(man['models'])[0]
    cases = {
        'runs/R5/s0/probs_test.npy': ('existing', 'runs/R5/s0/probs_test.npy'),
        member.rsplit('/', 1)[-1]: ('models', member),
    }
    for needle, (section, key) in cases.items():
        bad = json.loads(good)
        if section == 'existing':
            assert key in bad['existing'], f'manifest `existing` has no {key}'
            bad['existing'][key] = '0' * 64
        else:
            bad['models'][key]['probs_test']['sha256'] = '0' * 64
        path.write_text(json.dumps(bad, indent=1))
        res = run_module('scripts.p6_final', FINAL + ['--root', str(root), '--B', '50'], cwd=ROOT, timeout=900)
        out = res.stdout + res.stderr
        assert res.returncode != 0, f'scorer accepted a manifest with a wrong hash for {needle}'
        assert 'KeyError' not in out, f'labels were loaded before the manifest check ({needle}):\n{out[-1500:]}'
        assert needle in out, f'the exit must name the mismatching map {needle}:\n{out[-1500:]}'
        assert not list(
            (root / 'reports' / 'p6' / 'final').glob('test.*')
        ), 'a test output was written despite the mismatch'
    path.write_text(good)
