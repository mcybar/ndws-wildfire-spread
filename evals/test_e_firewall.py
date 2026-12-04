"""E-firewall: test labels are read only by authorized scorers, and only after
docs/DECISIONS.md contains `TEST-UNSEAL:` (D-029)."""
import ast
import re

import numpy as np
import pytest

from helpers import ROOT, build_sandbox, run_module

# convert_data.py produces the npz files, so it necessarily reads FireMask of every split (value checks only).
# p6_final.py is the gated P6 scorer (D-029); its gate and its exclusivity among P6 files are E-P6-40.
ALLOWED = {ROOT / 'scripts' / 'make_tables.py', ROOT / 'scripts' / 'convert_data.py', ROOT / 'scripts' / 'p6_final.py'}
# Both read test inputs only (baselines.py takes archive["x"] of ndws_test.npz, filter_spotting.py symlinks
# the file), yet match the regex lint through the `['y']` of train / val. The lint is waived for them; the
# load_split('test') check still applies. ALLOWED stays the list of label readers (E-P6-40 asserts it).
INPUT_ONLY = {ROOT / 'src' / 'baselines.py', ROOT / 'scripts' / 'filter_spotting.py'}
Y_ACCESS = re.compile(r"""\[\s*['"]y['"]\s*\]|\.y\b""")


def _py_files():
    return sorted(p for d in ('src', 'scripts') for p in (ROOT / d).rglob('*.py') if p not in ALLOWED)


def _is_test(node):
    return isinstance(node, ast.Constant) and node.value == 'test'


def _test_label_loads(tree):
    """load_split('test') calls whose label half is kept (anything but `x, _ = ...` or `load_split('test')[0]`)"""
    parent = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    bad = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call) and getattr(node.func, 'id', getattr(node.func, 'attr', None)) == 'load_split'
        ):
            continue
        if not (any(_is_test(a) for a in node.args[:1]) or any(_is_test(k.value) for k in node.keywords)):
            continue
        up = parent.get(node)
        if isinstance(up, ast.Subscript) and isinstance(up.slice, ast.Constant) and up.slice.value == 0:
            continue
        if (isinstance(up, ast.Assign) and len(up.targets) == 1 and isinstance(up.targets[0], ast.Tuple)
                and len(up.targets[0].elts) == 2 and isinstance(up.targets[0].elts[1], ast.Name)
                and up.targets[0].elts[1].id.startswith('_')):
            continue
        bad.append(node.lineno)
    return bad


def test_static_no_test_labels():
    hits = []
    for p in _py_files():
        text = p.read_text()
        rel = p.relative_to(ROOT)
        if p not in INPUT_ONLY and 'ndws_test' in text and Y_ACCESS.search(text):
            hits.append(f'{rel}: opens ndws_test and accesses y')
        hits += [f'{rel}:{ln}: load_split("test") keeps labels' for ln in _test_label_loads(ast.parse(text))]
    assert not hits, '\n'.join(hits)


def test_make_tables_refuses_test_without_unseal(tmp_path):
    assert (ROOT / 'scripts' / 'make_tables.py').exists(), 'scripts/make_tables.py missing'
    root = build_sandbox(tmp_path, unseal=False)
    before = {p for p in root.rglob('*') if '__pycache__' not in p.parts}
    res = run_module('scripts.make_tables', ['--split', 'test'], cwd=root)
    assert res.returncode != 0, 'make_tables --split test ran without TEST-UNSEAL'
    assert 'TEST-UNSEAL' in res.stdout + res.stderr, f'refusal must name the TEST-UNSEAL gate:\n{res.stderr[-2000:]}'
    after = {p for p in root.rglob('*') if '__pycache__' not in p.parts}
    assert not (after - before), f'files written before refusing: {sorted(map(str, after - before))}'


def test_unseal_gate_uses_selected_repo_root(tmp_path):
    """An unsealed working directory cannot authorize a sealed --root or NDWS_ROOT."""
    assert (ROOT / 'scripts' / 'make_tables.py').exists(), 'scripts/make_tables.py missing'
    scratch = build_sandbox(tmp_path / 'scratch', unseal=True)
    sealed = build_sandbox(tmp_path / 'sealed', unseal=False)
    before = {p for p in sealed.rglob('*') if '__pycache__' not in p.parts}
    for args, env in ((['--split', 'test', '--root', str(sealed)], None),
                      (['--split', 'test'], {'NDWS_ROOT': str(sealed)})):
        res = run_module('scripts.make_tables', args, cwd=scratch, env=env)
        assert res.returncode != 0 and 'TEST-UNSEAL' in res.stdout + res.stderr, (args, env, res.stderr[-1500:])
    after = {p for p in sealed.rglob('*') if '__pycache__' not in p.parts}
    assert not (after - before), sorted(map(str, after - before))


@pytest.mark.parametrize('kind', ['file', 'dir'])
def test_make_tables_external_data_uses_repo_authorization(tmp_path, monkeypatch, kind):
    from scripts.make_tables import make_tables

    root = build_sandbox(tmp_path/'repo', unseal=True, n=8)
    external = tmp_path/'external'
    external.mkdir()
    if kind == 'dir':
        (root/'data').rename(external/'data')
        (root/'data').symlink_to(external/'data', target_is_directory=True)
    else:
        (root/'data'/'ndws_test.npz').rename(external/'ndws_test.npz')
        (root/'data'/'ndws_test.npz').symlink_to(external/'ndws_test.npz')

    def stop_before_labels(*args, **kwargs):
        raise RuntimeError('authorized; labels not read')

    monkeypatch.setattr(np, 'load', stop_before_labels)
    with pytest.raises(RuntimeError, match='authorized; labels not read'):
        make_tables(root=root, split='test')
    (root/'docs'/'DECISIONS.md').write_text('# Sealed\n')
    with pytest.raises(SystemExit, match='TEST-UNSEAL'):
        make_tables(root=root, split='test')
