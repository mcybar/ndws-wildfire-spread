"""E-P6-44 (F-3, U-1): dress rehearsal of the test path. The scorer runs in test mode on a scratch root whose
`data/ndws_test.npz` holds the real test inputs and SYNTHETIC labels made from those inputs alone; the single
real run cannot then fail or mis-score for a reason a test-shaped input would have shown. The real test labels
are never read. Requires frozen ensemble artifacts and the input manifest (D-029, D-033)."""
import json
import os
import re

import numpy as np

from helpers import (
    P6DIR,
    ROOT,
    Scene,
    artifact,
    build_p6_sandbox,
    close,
    cut,
    frozen_rows,
    git,
    keras_pr_auc_ref,
    layout,
    load_json,
    load_map,
    once,
    pinned,
    row_map,
    run_module,
    seed_tags,
    synthetic_test_labels,
    tree_state,
)

CODE = ['src/p6.py', 'src/spread.py', 'src/metrics.py', 'scripts/p6_final.py']
DECIMAL = re.compile(r'\d\.\d')


@once
def _rehearsal(tmp_path_factory):
    pinned()
    for f in ('infer_manifest.json', 'val.json'):
        artifact(P6DIR / 'final' / f)
    artifact(ROOT / 'scripts' / 'p6_final.py')
    box = tmp_path_factory.mktemp('p6_rehearsal')
    root, line = build_p6_sandbox(box / 'root', synthetic_test_labels)
    before = tree_state('reports', 'docs', 'runs', 'climb/runs', 'data/splits')
    args = ['--split', 'test', '--root', str(root), '--B', '200']
    first = run_module('scripts.p6_final', args, cwd=ROOT, timeout=1800)
    second = run_module('scripts.p6_final', args + ['--out', str(box / 'second')], cwd=ROOT, timeout=1800)
    with np.load(root / 'data' / 'ndws_test.npz') as d:
        scene = Scene(d['x'], d['y'])                 # the sandbox file: synthetic labels
    return dict(root=root, box=box, line=line, runs=(first, second), scene=scene,
                untouched=tree_state('reports', 'docs', 'runs', 'climb/runs', 'data/splits') == before)


def _doc(r, which=0):
    out = r['root'] / 'reports' / 'p6' / 'final' if which == 0 else r['box'] / 'second'
    assert (
        r['runs'][which].returncode == 0
    ), f'test mode exited {r["runs"][which].returncode} in the rehearsal root:\n{r["runs"][which].stderr[-3000:]}'
    return load_json(artifact(out / 'test.json'))


def test_e44_runs_and_writes_only_in_the_sandbox(tmp_path_factory):
    r = _rehearsal(tmp_path_factory)
    _doc(r, 0), _doc(r, 1)
    artifact(r['root'] / 'reports' / 'p6' / 'final' / 'test.md')
    assert not (r['root'] / 'reports' / 'p6' / 'final' / 'test.json.tmp').exists(), 'test.json.tmp left behind'
    assert r['untouched'], 'the rehearsal changed a file under MAIN reports/, docs/, runs/, climb/runs/ or data/splits/'
    for res in r['runs']:
        lines = [l for l in res.stdout.splitlines() if l.strip()]
        early = [l for l in lines[:-1] if DECIMAL.search(l)]
        assert not early, (
            'stdout carries numbers before the one summary line (nothing may be printed before the write):\n'
            + '\n'.join(early[:5])
        )


def test_e44_nothing_printed_when_the_write_fails(tmp_path_factory):
    """ALLPIX-only test run into a read-only directory: the atomic write fails, and no metric may have reached stdout"""
    r = _rehearsal(tmp_path_factory)
    locked = r['box'] / 'locked'
    locked.mkdir(exist_ok=True)
    os.chmod(locked, 0o555)
    res = run_module(
        'scripts.p6_final',
        ['--split', 'test', '--root', str(r['root']), '--frames', 'ALLPIX', '--out', str(locked)],
        cwd=ROOT,
        timeout=1500,
    )
    os.chmod(locked, 0o755)
    assert res.returncode != 0, 'the scorer reported success without being able to write test.json'
    assert not list(locked.iterdir())
    leaked = [l for l in res.stdout.splitlines() if DECIMAL.search(l)]
    assert not leaked, 'metrics were printed before test.json was on disk:\n' + '\n'.join(leaked[:5])


def test_e44_rows_are_the_frozen_list(tmp_path_factory):
    doc = _doc(_rehearsal(tmp_path_factory))
    frozen, contrasts = frozen_rows()
    frames, cons, subsets = layout(doc)
    for frame in frozen:
        assert frames.get(frame) == frozen[frame], (
            f'{frame}: missing {sorted(set(frozen[frame]) - set(frames.get(frame, {})))}, '
            f'extra {sorted(set(frames.get(frame, {})) - set(frozen[frame]))}, or wrong variants / crops'
        )
    assert (
        set(frames) == set(frozen) and cons == contrasts
    ), f'contrasts: missing {sorted(contrasts - cons)}, extra {sorted(cons - contrasts)}'
    assert subsets == {'test'}, f'subsets {subsets}'
    ids = [row for rows in frames.values() for row in rows] + sorted(cons)
    assert not [i for i in ids if '_pre' in i], 'a pre-retrain row or contrast reached test mode'
    meta = doc['meta']
    assert (
        meta['split'] == 'test'
        and meta['list'] == 'P6-TEST-ROWS-v2'
        and meta['thr_from'] == 'val_search'
        and meta['n_tiles'] == 1689
    )


def test_e44_scores_match_the_synthetic_labels(tmp_path_factory, p6val):
    from src import spread as S
    from src.metrics import ap_pooled
    r = _rehearsal(tmp_path_factory)
    doc, sc, v = _doc(r), r['scene'], p6val
    for frame, row in (('F64', 'bandhv_ens'), ('W48', 'cr25_A_ens')):
        thr = v.thr(row_map(row, v, frame), frame)                  # from val_search, never from test
        p, t = row_map(row, sc, frame, split='test'), sc.target(frame)
        own = dict(band_ap=ap_pooled(p, t), f1=S.f1_at(p, t, thr), recall_top20=S.budget_recall(p, t, 0.2), thr=thr,
                   n_cand=int((t != -1).sum()), n_pos=int((t == 1).sum()))
        got = doc['frames'][frame][row]['centre']['test']
        bad = [f'{k}: {got[k]} vs {o}' for k, o in own.items() if not close(got[k], o, 1e-6)]
        assert not bad, f'{frame} {row} against the synthetic labels: {bad}'
        assert got['ap_lo'] <= got['band_ap'] <= got['ap_hi']
    p = load_map('R4', 's0', 'test')
    own = [
        keras_pr_auc_ref(cut(p, off, 32), cut(sc.y, off, 32))
        for off in (np.random.default_rng(100 + k).integers(0, 33, (sc.n, 2)) for k in range(5))
    ]
    got = doc['frames']['ALLPIX']['R4_s0']['crop32']['test']
    assert (
        abs(got['keras_pr_auc'] - np.mean(own)) <= 1e-6
    ), f'R4_s0 crop32 keras_pr_auc {got["keras_pr_auc"]} vs {np.mean(own)}'
    t = sc.target()
    own = [ap_pooled(load_map('R7', s, 'test'), t) - ap_pooled(load_map('R6', s, 'test'), t) for s in seed_tags('R7')]
    got = doc['contrasts']['F64:centre:R7-R6']['test']
    assert (
        np.abs(np.subtract(got['per_seed'], own)).max() <= 1e-6
    ), f'F64:centre:R7-R6 per_seed {got["per_seed"]} vs {own}'


def test_e44_thresholds_are_those_of_val(tmp_path_factory):
    doc, val = _doc(_rehearsal(tmp_path_factory)), load_json(artifact(P6DIR / 'final' / 'val.json'))
    bad = [f'{f}/{row}/{variant}: test {cell["test"]["thr"]} vs val {val["frames"][f][row][variant]["confirm"]["thr"]}'
           for f in ('F64', 'W48') for row, vs in doc['frames'][f].items() for variant, cell in vs.items()
           if cell['test']['thr'] != val['frames'][f][row][variant]['confirm']['thr']]
    assert not bad, '\n'.join(bad[:15])


def test_e44_meta_ties_the_run_to_its_inputs(tmp_path_factory):
    r = _rehearsal(tmp_path_factory)
    meta, man = _doc(r)['meta'], load_json(P6DIR / 'final' / 'infer_manifest.json')
    assert meta['unseal_line'] == r['line'], f'meta.unseal_line {meta["unseal_line"]!r}'
    tail = lambda path: '/'.join(str(path).split('/')[-3:])  # runs/fin_bandhv_s1/probs_test.npy, R5/s0/probs_test.npy
    want = {tail(m['probs_test']['path']): m['probs_test']['sha256'] for m in man['models'].values()}
    want.update({tail(k): h for k, h in man['existing'].items()})
    got = {tail(k): h for k, h in meta['inputs'].items() if str(k).endswith('probs_test.npy')}
    assert got == want, (
        'meta.inputs differs from the manifest for'
        f' {sorted(k for k in want.keys() | got.keys() if want.get(k) != got.get(k))[:8]}'
    )
    assert meta['code'] == {
        f: git('hash-object', f).strip() for f in CODE
    }, 'meta.code is not the blob hashes of the scorer files'


def test_e44_deterministic(tmp_path_factory):
    r = _rehearsal(tmp_path_factory)
    a, b = _doc(r, 0), _doc(r, 1)
    for part in ('frames', 'contrasts'):
        assert json.dumps(a[part], sort_keys=True) == json.dumps(
            b[part], sort_keys=True
        ), f'two runs of test mode differ in `{part}`'
