"""E-P6-22 (B-3): the temperature is fitted on val_search target cells only and the reported calibration is real.
bandhv and cr25_A are the retrained ensembles."""
import numpy as np

from helpers import (
    ANCHOR,
    P6DIR,
    ROOT,
    artifact,
    build_code_sandbox,
    close,
    ens_map,
    json_diff,
    load_json,
    once,
    p6_run,
    pdf_pages,
    pinned,
    run_module,
    write_val,
)

FRAMES = {'R5': 'F64', 'cr25_A': 'W48'}
KNOWN = {'cr25_A': 'cr25_A:top3:W48'}


@once
def _committed():
    pinned()
    return load_json(artifact(P6DIR / 'calib' / 'calibration.json'))


@once
def _rerun(tmp_path_factory):
    pinned()
    artifact(ROOT / 'scripts' / 'p6_calib.py')
    out = tmp_path_factory.mktemp('p6_calib')
    p6_run('scripts.p6_calib', ['--out', out, '--figs', out], timeout=600)
    return load_json(artifact(out / 'calibration.json')), out


def _cells(v, name, idx):
    """ensemble probabilities (float64) and labels on the target cells of the row's frame"""
    frame = FRAMES[name]
    p, t = v.fit(ens_map(name), frame)[idx], v.target(frame)[idx]
    keep = t != -1
    return p[keep].astype(np.float64), t[keep].astype(np.float64)


def _nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def _scale(p, T):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) / T))


def _fit(p, y):
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(
        lambda a: _nll(_scale(p, np.exp(a)), y), bounds=(-3, 3), method='bounded', options=dict(xatol=1e-8)
    )
    return float(np.exp(res.x))


def _ece_mass(p, y, bins=15):
    order = np.argsort(p, kind='stable')
    parts = np.array_split(order, bins)
    return float(sum(abs((p[i] - y[i]).sum()) for i in parts) / len(p))


def test_e22_rows_and_frames():
    doc = _committed()
    assert sorted(doc['rows']) == sorted(FRAMES)
    assert {k: r['frame'] for k, r in doc['rows'].items()} == FRAMES
    assert doc['meta']['fit'] == 'val_search' and doc['meta']['report'] == 'val_confirm' and doc['meta'].get('git_sha')


def test_e22_temperature_is_the_val_search_minimiser(p6val):
    doc = _committed()
    for name in FRAMES:
        p, y = _cells(p6val, name, p6val.S)
        row, T = doc['rows'][name], _fit(p, y)
        assert abs(row['T'] / T - 1) <= 1e-3, f'{name}: T {row["T"]} vs the NLL minimiser on val_search cells {T}'
        before, after = _nll(p, y), _nll(_scale(p, row['T']), y)
        assert close(row['search']['nll_before'], before, 1e-6) and close(row['search']['nll_after'], after, 1e-6), \
            f'{name}: search NLL {row["search"]} vs independent {before}, {after}'
        assert row['search']['nll_after'] <= row['search']['nll_before']


def test_e22_temperature_ignores_val_confirm_labels(tmp_path, p6val):
    """In a scratch repo, shuffling confirm labels leaves T fixed; shuffling search labels moves it."""
    doc, v = _committed(), p6val
    rng = np.random.default_rng(0)
    T = {}
    box = None
    for half, idx in (('confirm', v.C), ('search', v.S)):
        y = v.y.copy()
        y[idx] = y[rng.permutation(idx)]
        if box is None:
            box = build_code_sandbox(tmp_path / 'box', y)
        else:
            write_val(box, y)
        out = tmp_path / f'out_{half}'
        res = run_module(
            'scripts.p6_calib',
            ['--out', str(out), '--figs', str(out)],
            cwd=box,
            timeout=600,
            env={'NDWS_DEVICE': 'cpu'},
        )
        assert (
            res.returncode == 0
        ), f'p6_calib failed in the sandbox with shuffled val_{half} labels:\n{res.stderr[-3000:]}'
        T[half] = {k: r['T'] for k, r in load_json(out / 'calibration.json')['rows'].items()}
    for name in FRAMES:
        ref = doc['rows'][name]['T']
        assert (
            abs(T['confirm'][name] / ref - 1) <= 1e-9
        ), f'{name}: T moved from {ref} to {T["confirm"][name]} when val_confirm labels were shuffled'
        assert (
            abs(T['search'][name] / ref - 1) > 1e-2
        ), f'{name}: T did not react to shuffled val_search labels ({ref} -> {T["search"][name]})'


def test_e22_ap_unchanged_and_known(p6val):
    from src.metrics import ap_pooled
    doc, ref = _committed(), pinned()
    for name in FRAMES:
        c = doc['rows'][name]['confirm']
        assert (
            abs(c['before']['band_ap'] - c['after']['band_ap']) <= 1e-6
        ), f'{name}: temperature scaling changed the AP'
        known, tol = (ref['ref'][KNOWN[name]], 1e-6) if name in KNOWN else (ANCHOR['R5:F64'], 1e-4)
        assert abs(c['before']['band_ap'] - known) <= tol, f'{name}: band_ap {c["before"]["band_ap"]} vs known {known}'
        p, y = _cells(p6val, name, p6val.C)
        assert abs(c['before']['band_ap'] - ap_pooled(p, y)) <= 1e-6


def test_e22_metrics_recomputed(p6val):
    """ECE (15 equal-width and equal-mass bins), Brier and NLL on val_confirm cells before and after scaling.
    `before` at 1e-9; `after` at 1e-6 (ECE 1e-5): the contract does not fix float32 or float64 for the scaled map.
    Equal-mass ECE at 1e-4: where ties fall between bins is not fixed either"""
    from src import metrics as M
    doc = _committed()
    bad = []
    for name in FRAMES:
        p, y = _cells(p6val, name, p6val.C)
        row = doc['rows'][name]
        for when, q, tol, tol_ece in (('before', p, 1e-9, 1e-9), ('after', _scale(p, row['T']), 1e-6, 1e-5)):
            own = dict(
                ece15=(M.ece(q, y, bins=15), tol_ece),
                ece15_mass=(_ece_mass(q, y), 1e-4),
                brier=(M.brier(q, y), tol),
                nll=(_nll(q, y), max(tol, 1e-7)),
            )
            got = row['confirm'][when]
            bad += [f'{name}/{when}/{k}: {got[k]} vs {o}' for k, (o, tl) in own.items() if not close(got[k], o, tl)]
    assert not bad, '\n'.join(bad)


def test_e22_reliability(p6val):
    doc = _committed()
    for name in FRAMES:
        p, y = _cells(p6val, name, p6val.C)
        for when in ('before', 'after'):
            bins = doc['rows'][name]['reliability'][when]
            n = np.array([b['n'] for b in bins])
            mean_p, frac = np.array([b['mean_p'] for b in bins]), np.array([b['frac_pos'] for b in bins])
            assert len(bins) == 15 and n.sum() == len(
                y
            ), f'{name}/{when}: {len(bins)} bins, {n.sum()} cells of {len(y)}'
            assert (
                0.5 * n.mean() <= n.min() and n.max() <= 1.5 * n.mean()
            ), f'{name}/{when}: bins are not equal-mass: {n.tolist()}'
            assert (np.diff(mean_p) >= 0).all(), f'{name}/{when}: mean_p not sorted'
            assert (
                abs(np.average(frac, weights=n) - y.mean()) <= 1e-9
            ), f'{name}/{when}: frac_pos does not average to the base rate'
        q = _scale(p, doc['rows'][name]['T'])
        after = doc['rows'][name]['reliability']['after']
        assert abs(np.average([b['mean_p'] for b in after], weights=[b['n'] for b in after]) - q.mean()) <= 1e-6


def test_e22_rerun_and_figure(tmp_path_factory):
    doc = _committed()
    rerun, out = _rerun(tmp_path_factory)
    diff = json_diff(doc, rerun, tol=1e-12, skip=('meta',))
    assert not diff, 'rerun differs from the committed calibration.json:\n' + '\n'.join(diff[:15])
    for fig in (artifact(P6DIR / 'figs' / 'fig_reliability.pdf'), artifact(out / 'fig_reliability.pdf')):
        assert pdf_pages(fig) >= 1
    assert (out / 'calibration.md').exists()
