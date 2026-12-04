"""E-figures (B-3): scripts/make_figures.py on the synthetic sandbox (no test npz present: figures are val-only)."""
import re

import numpy as np

from helpers import CH, ROOT, build_sandbox, run_module


def _run(tmp, extra=()):
    assert (ROOT / 'scripts' / 'make_figures.py').exists(), 'scripts/make_figures.py missing'
    root = build_sandbox(tmp, with_test_data=False)
    out = tmp / 'figs'
    res = run_module('scripts.make_figures', ['--root', str(root), '--out-dir', str(out), *extra], cwd=root)
    return root, out, res


def _indices(stdout):
    m = re.search(r'fixed qualitative val indices: \[([^\]]*)\]', stdout)
    assert m, stdout[-2000:]
    return [int(v) for v in m.group(1).split(',') if v.strip()]


def test_figures_written_val_only(tmp_path):
    root, out, res = _run(tmp_path)
    assert res.returncode == 0, res.stderr[-3000:]
    for name in ('fig1_pipeline', 'fig_qual', 'fig_curves'):
        pdf = out / f'{name}.pdf'
        assert pdf.exists() and pdf.read_bytes()[:4] == b'%PDF', name


def test_qualitative_selection_fixed_and_prediction_free(tmp_path):
    """tiles = upper wind-speed tercile, growing with previous fire, sorted by new-fire count then index;
    rewriting the R6/R7 probability maps must not change the selection"""
    root, out, res = _run(tmp_path)
    assert res.returncode == 0, res.stderr[-3000:]
    got = _indices(res.stdout)
    with np.load(root / 'data' / 'ndws_val.npz') as d:
        x, y = d['x'], d['y']
    speed = x[:, CH['vs']].astype(np.float32).mean((1, 2))
    new = ((y == 1) & (x[:, CH['PrevFireMask']] == 0)).sum((1, 2))
    ok = np.flatnonzero((speed >= np.quantile(speed, 2 / 3)) & (new > 0)
                        & (x[:, CH['PrevFireMask']] == 1).any((1, 2)))
    want = sorted(ok, key=lambda i: (-new[i], i))[:4]
    assert got == [int(i) for i in want], (got, want)
    for row in ('R6', 'R7'):
        for p in (root / 'runs' / row).glob('s*/probs_val.npy'):
            np.save(p, np.random.default_rng(1).random(np.load(p).shape).astype(np.float16))
    res2 = run_module('scripts.make_figures', ['--root', str(root), '--out-dir', str(out)], cwd=root)
    assert res2.returncode == 0 and _indices(res2.stdout) == got
