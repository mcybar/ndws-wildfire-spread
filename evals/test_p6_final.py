"""E-P6-42 (F-1, U-1): the scoring code that will run on test is correct on val, where the answers are known:
frames F64 and W48, the six band variants, thresholds from val_search, contrasts.
E-P6-43 (F-2, U-1): frame ALLPIX uses the estimator and crop of Huot et al.; needs no fin_* map and runs
with synthetic ALLPIX maps. D-029, D-033. Every number is recomputed here from the
member maps and val labels with src.spread / src.metrics; scripts/p6_final.py is only run, never imported
for a reference value."""
import numpy as np

from helpers import (
    ANCHOR,
    BOOT_KEYS,
    P6DIR,
    ROOT,
    artifact,
    close,
    cut,
    frozen_rows,
    json_diff,
    keras_pr_auc_ref,
    layout,
    load_json,
    load_map,
    once,
    p6_run,
    pinned,
    row_map,
    run_audited,
    seed_tags,
    val_only_rows,
)

TABLE3 = ROOT / 'reports' / 'spread' / 'val_rows.json'
PUBLISHED = {'huot_nn': 0.284, 'huot_persistence': 0.115, 'huot_logreg': 0.198, 'esparza_convae_64': 0.327}
CODE = ['src/p6.py', 'src/spread.py', 'src/metrics.py', 'scripts/p6_final.py']


@once
def _val_doc():
    pinned()
    return load_json(artifact(P6DIR / 'final' / 'val.json'))


@once
def _rerun_band(tmp_path_factory):
    pinned()
    artifact(ROOT / 'scripts' / 'p6_final.py')
    out = tmp_path_factory.mktemp('p6_final_band')
    p6_run('scripts.p6_final', ['--split', 'val', '--frames', 'F64,W48', '--out', out, '--B', 200], timeout=1800)
    assert (out / 'val.md').exists(), 'val.md not written'
    return load_json(artifact(out / 'val.json'))


@once
def _rerun_allpix(tmp_path_factory):
    artifact(ROOT / 'scripts' / 'p6_final.py')
    out = tmp_path_factory.mktemp('p6_final_allpix')
    res, opened = run_audited(
        '-m', 'scripts.p6_final', ['--split', 'val', '--frames', 'ALLPIX', '--out', out], out / 'open.log', timeout=1500
    )
    assert res.returncode == 0, f'p6_final --split val --frames ALLPIX exited {res.returncode}:\n{res.stderr[-3000:]}'
    return load_json(artifact(out / 'val.json')), opened


def _subsets(v):
    return {'confirm': v.C, 'full': np.arange(v.n)}


class Maps:
    """row id x frame -> probability map, loaded once"""

    def __init__(self, v, rules):
        self.v, self.rules, self.memo = v, rules, {}

    def __call__(self, row, frame):
        if (row, frame) not in self.memo:
            self.memo[row, frame] = row_map(row, self.v, frame, rules=self.rules)
        return self.memo[row, frame]


# ---- E-P6-42 --------------------------------------------------------------------------------------

def test_e42_rows_variants_subsets():
    doc = _val_doc()
    frozen, contrasts = frozen_rows()
    extra, extra_contrasts = val_only_rows()
    frames, cons, subsets = layout(doc)
    assert subsets == {'confirm', 'full'}, f'subsets {subsets}'
    for frame in ('F64', 'W48'):
        want = {**frozen[frame], **extra[frame]}
        assert frames[frame] == want, (
            f'{frame}: missing rows {sorted(set(want) - set(frames[frame]))}, unexpected'
            f' {sorted(set(frames[frame]) - set(want))}, wrong variants'
            f' {sorted(r for r in want.keys() & frames[frame].keys() if want[r] != frames[frame][r])}'
        )
    assert frames['ALLPIX'] == frozen['ALLPIX'], 'the committed val.json must hold all three frames'
    assert cons == contrasts | extra_contrasts, (
        f'contrasts: missing {sorted((contrasts | extra_contrasts) - cons)}, unexpected'
        f' {sorted(cons - contrasts - extra_contrasts)}'
    )
    meta = doc['meta']
    assert meta['split'] == 'val' and meta['list'] == 'P6-TEST-ROWS-v2' and meta['thr_from'] == 'val_search'
    assert (meta['B'], meta['seed'], meta['n_tiles']) == (2000, 0, 1877) and meta.get('git_sha') and meta.get('cmd')
    assert sorted(meta['code']) == sorted(CODE) and 'unseal_line' not in meta


def test_e42_known_numbers(p6val):
    """fixed anchors of the first training and R5 (1e-4), the pinned retrained ensembles (ref.json, 1e-6), and
    every S.evaluate key of bandhv_ens and cr25_A_ens from the fin member maps"""
    doc, ref, v = _val_doc(), pinned(), p6val
    cell = lambda frame, row: doc['frames'][frame][row]['centre']['confirm']
    pre = cell('F64', 'bandhv_pre_ens')
    got = dict(
        band_ap=round(pre['band_ap'], 4),
        f1=round(pre['f1'], 3),
        prec_at_r80=round(pre['prec_at_r80'], 3),
        recall_top20=round(pre['recall_top20'], 3),
        dir_within45=round(pre['dir_within45'], 3),
        top1=round(pre['top1'], 3),
    )
    assert got == dict(
        band_ap=0.2608, f1=0.328, prec_at_r80=0.180, recall_top20=0.460, dir_within45=0.427, top1=0.442
    ), f'bandhv_pre_ens: {got}'
    for frame, row, key in (
        ('F64', 'R5_ens', 'R5:F64'),
        ('W48', 'bandhv_pre_ens', 'bandhv_pre:top3:W48'),
        ('W48', 'cr25_A_pre_ens', 'cr25_A_pre:top3:W48'),
    ):
        assert (
            abs(cell(frame, row)['band_ap'] - ANCHOR[key]) <= 1e-4
        ), f'{frame} {row}: {cell(frame, row)["band_ap"]} vs anchor {ANCHOR[key]}'
    for frame, row, key in (
        ('F64', 'bandhv_ens', 'bandhv:top3:F64'),
        ('W48', 'bandhv_ens', 'bandhv:top3:W48'),
        ('W48', 'cr25_A_ens', 'cr25_A:top3:W48'),
    ):
        assert (
            abs(cell(frame, row)['band_ap'] - ref['ref'][key]) <= 1e-6
        ), f'{frame} {row}: {cell(frame, row)["band_ap"]} vs ref.json {ref["ref"][key]}'
    bad = []
    for frame, row in (('F64', 'bandhv_ens'), ('W48', 'cr25_A_ens')):
        p = row_map(row, v, frame)
        thr = v.thr(p, frame)
        for subset, idx in _subsets(v).items():
            own = v.evaluate(p, frame, 'centre', idx, thr)
            t = v.target(frame)[idx]
            own.update(n_cand=int((t != -1).sum()), n_pos=int((t == 1).sum()))
            got = doc['frames'][frame][row]['centre'][subset]
            bad += [
                f'{frame}/{row}/{subset}/{k}: {got.get(k)} vs {o}'
                for k, o in own.items()
                if k not in got or not close(got[k], o, 1e-6)
            ]
    assert not bad, '\n'.join(bad[:20])


def test_e42_equals_table3():
    """the rules and R5 on the four variants of Table 3, single R5 seeds on centre: every S.evaluate key (1e-6)"""
    doc, old = _val_doc(), load_json(TABLE3)
    bad = []
    pairs = [
        (r, old[r]['s0'], ('centre', 'main', 'km3', 'connected'))
        for r in ('B_dist', 'B_downwind', 'B_downwind_upslope')
    ]
    pairs += [('R5_ens', old['R5']['ens'], ('centre', 'main', 'km3', 'connected'))]
    pairs += [(f'R5_{s}', old['R5'][s], ('centre',)) for s in seed_tags('R5')]
    for row, rec, variants in pairs:
        for variant in variants:
            for subset in ('confirm', 'full'):
                got = doc['frames']['F64'][row][variant][subset]
                bad += [
                    f'{row}/{variant}/{subset}/{k}: {got.get(k)} vs Table 3 {o}'
                    for k, o in rec[variant][subset].items()
                    if k not in got or not close(got[k], o, 1e-6)
                ]
    assert not bad, '\n'.join(bad[:20])


def test_e42_thresholds_from_val_search(p6val, p6rules):
    """Every row/frame/variant uses its map's F1-optimal val_search threshold in both subsets."""
    doc, v, maps = _val_doc(), p6val, Maps(p6val, p6rules)
    bad = []
    for frame in ('F64', 'W48'):
        for row, variants in doc['frames'][frame].items():
            for variant, cell in variants.items():
                own = v.thr(maps(row, frame), frame, variant)
                if not (close(cell['confirm']['thr'], own, 1e-7) and cell['confirm']['thr'] == cell['full']['thr']):
                    bad.append(
                        f'{frame}/{row}/{variant}: confirm {cell["confirm"]["thr"]}, full {cell["full"]["thr"]},'
                        f' val_search optimum {own}'
                    )
    assert not bad, '\n'.join(bad[:20])


def test_e42_variants(p6val):
    doc, v = _val_doc(), p6val
    p = row_map('bandhv_ens', v, 'F64')
    row = doc['frames']['F64']['bandhv_ens']
    for subset, idx in _subsets(v).items():
        for variant in ('km3_centre', 'connected_centre', 'km3', 'connected'):
            t = v.target('F64', variant)[idx]
            got = row[variant][subset]
            assert (got['n_cand'], got['n_pos']) == (
                int((t != -1).sum()),
                int((t == 1).sum()),
            ), f'{variant}/{subset}: target of {got["n_cand"]} cells'
            assert abs(got['band_ap'] - v.ap(p, 'F64', variant, idx)) <= 1e-6, f'{variant}/{subset}: band_ap'
        n = {k: row[k][subset]['n_cand'] for k in row}
        assert n['km3'] < n['main'] and n['km3_centre'] < n['centre']
        for masked, plain in (('centre', 'main'), ('km3_centre', 'km3'), ('connected_centre', 'connected')):
            assert (
                0 < n[plain] - n[masked] <= 25 * len(idx)
            ), f'{subset}: {plain} {n[plain]} vs {masked} {n[masked]} candidates'


def test_e42_w48_frame(p6val, p6rules):
    """W48 targets come from the window inputs with the centre 5x5 masked before the cut; rules use window geometry"""
    doc, v, maps = _val_doc(), p6val, Maps(p6val, p6rules)
    t = v.target('W48')
    assert t.shape == (1877, 48, 48)
    for row in (
        'cr25_A_ens',
        'bandhv_ens',
        'R5_ens',
        'B_dist',
        'B_downwind',
        'B_downwind_upslope',
        'cr25_A_s2',
        'bandhv_s4',
    ):
        for subset, idx in _subsets(v).items():
            got = doc['frames']['W48'][row]['centre'][subset]
            assert (got['n_cand'], got['n_pos']) == (
                int((t[idx] != -1).sum()),
                int((t[idx] == 1).sum()),
            ), f'W48/{row}/{subset}: target cells'
            own = v.ap(maps(row, 'W48'), 'W48', idx=idx)
            assert (
                abs(got['band_ap'] - own) <= 1e-6
            ), f'W48/{row}/{subset}: band_ap {got["band_ap"]} vs independent {own}'
    full = doc['frames']['F64']['B_dist']['centre']['confirm']['band_ap']
    assert (
        abs(doc['frames']['W48']['B_dist']['centre']['confirm']['band_ap'] - full) > 1e-4
    ), 'W48 B_dist equals the full-tile number'


def test_e42_contrasts(p6val):
    from src.metrics import ap_pooled
    doc, v = _val_doc(), p6val
    t = v.target()
    for pair in ('R6-R5', 'R7-R6', 'R7-R7b'):
        a, b = pair.split('-')
        c = doc['contrasts'][f'F64:centre:{pair}']
        for subset, idx in _subsets(v).items():
            own = [
                ap_pooled(load_map(a, s)[idx], t[idx]) - ap_pooled(load_map(b, s)[idx], t[idx]) for s in seed_tags(a)
            ]
            got = c[subset]
            assert (
                len(got['per_seed']) == 5 == len(got['seeds'])
                and np.abs(np.subtract(got['per_seed'], own)).max() <= 1e-6
            ), f'F64:centre:{pair}/{subset}: per_seed'
            assert abs(got['delta'] - np.mean(own)) <= 2e-3 and got['n_pos'] == sum(d > 0 for d in own)
    rec = load_json(ROOT / 'reports/spread/contrasts.json')['confirm:centre:R7-R6']
    assert abs(doc['contrasts']['F64:centre:R7-R6']['confirm']['delta'] - rec['delta']) <= 1e-3
    for key in (
        'F64:centre:bandhv_ens-R5_ens',
        'W48:centre:bandhv_ens-cr25_A_ens',
        'W48:centre:cr25_A_ens-R5_ens',
        'F64:centre:bandhv_ens-bandhv_pre_ens',
    ):
        frame, _, pair = key.split(':')
        a, b = pair.split('-')
        own = v.ap(row_map(a, v, frame), frame) - v.ap(row_map(b, v, frame), frame)
        got = doc['contrasts'][key]['confirm']
        assert len(got['per_seed']) == 1 and abs(got['per_seed'][0] - own) <= 1e-6, f'{key}: {got["per_seed"]} vs {own}'
    out = [
        f'{k}/{s}' for k, c in doc['contrasts'].items() for s, r in c.items() if not r['lo'] <= r['delta'] <= r['hi']
    ]
    assert not out, f'contrast delta outside its interval: {out}'
    out = [
        f'{f}/{r}/{var}/{s}'
        for f in ('F64', 'W48')
        for r, vs in doc['frames'][f].items()
        if r.endswith('_ens') or r.startswith('B_')
        for var, cell in vs.items()
        for s, m in cell.items()
        if not m['ap_lo'] <= m['band_ap'] <= m['ap_hi']
    ]
    assert not out, f'ensemble / rule AP outside its interval (or no interval): {out}'


def test_e42_rerun_equals_committed(tmp_path_factory):
    doc, rerun = _val_doc(), _rerun_band(tmp_path_factory)
    assert sorted(rerun['frames']) == ['F64', 'W48'] and rerun['meta']['B'] == 200
    diff = json_diff({f: doc['frames'][f] for f in ('F64', 'W48')}, rerun['frames'], tol=1e-12, skip=BOOT_KEYS)
    diff += json_diff(
        {k: c for k, c in doc['contrasts'].items() if not k.startswith('ALLPIX')},
        rerun['contrasts'],
        tol=1e-12,
        skip=BOOT_KEYS,
    )
    assert not diff, 'rerun (B=200) differs from the committed val.json outside the bootstrap fields:\n' + '\n'.join(
        diff[:15]
    )


# ---- E-P6-43 --------------------------------------------------------------------------------------

def _allpix(p, y):
    from src.metrics import ap_pooled
    return ap_pooled(p, y), keras_pr_auc_ref(p, y)


def test_e43_keras_pr_auc(tmp_path_factory, p6val):
    """the contract estimator against the independent's implementation of the TF interpolation, on a continuous map
    (R4, the Huot autoencoder) and on a binary one (R1, persistence)"""
    from src.metrics import ap_pooled
    doc, _ = _rerun_allpix(tmp_path_factory)
    from scripts.p6_final import keras_pr_auc
    y = p6val.y
    r4, r1 = load_map('R4', 's0'), load_map('R1', 's0')
    for name, p in (('R4', r4), ('R1', r1)):
        own = keras_pr_auc_ref(p, y)
        assert (
            abs(keras_pr_auc(p, y) - own) <= 1e-9 and abs(keras_pr_auc(p, y, n=200) - own) <= 1e-9
        ), f'{name}: keras_pr_auc {keras_pr_auc(p, y)} vs independent {own}'
        got = doc['frames']['ALLPIX'][f'{name}_s0']['full64']['full']
        assert (
            abs(got['keras_pr_auc'] - own) <= 1e-9 and abs(got['ap'] - ap_pooled(p, y)) <= 1e-6
        ), f'{name}_s0 full64: {got}'
    assert set(np.unique(r1)) <= {0., 1.}
    assert (
        abs(keras_pr_auc_ref(r1, y) - ap_pooled(r1, y)) > 1e-3
    ), 'on a binary predictor the interpolated PR-AUC must differ from sklearn AP'
    assert (
        abs(keras_pr_auc_ref(r4, y) - ap_pooled(r4, y)) < 0.01
    ), 'on continuous scores the two estimators should agree to 0.01'
    assert (
        abs(keras_pr_auc_ref(r4, y, n=50) - keras_pr_auc_ref(r4, y)) > 1e-7
    ), 'independent reference ignores the threshold count'


def test_e43_full64_equals_the_training_record(tmp_path_factory):
    doc, _ = _rerun_allpix(tmp_path_factory)
    for row, run in [('R4_s0', 'runs/R4/s0')] + [(f'R5_{s}', f'runs/R5/{s}') for s in seed_tags('R5')]:
        rec = load_json(ROOT / run / 'metrics.json')['val']['ap_pooled']
        got = doc['frames']['ALLPIX'][row]['full64']['full']['ap']
        assert abs(got - rec) <= 5e-4, f'{row}: full-tile AP {got} vs metrics.json {rec}'


def test_e43_crops(tmp_path_factory, p6val):
    doc, _ = _rerun_allpix(tmp_path_factory)
    v, y = p6val, p6val.y
    for row in ('R4_s0', 'R5_ens'):
        p = row_map(row, v, 'F64')
        own = [
            _allpix(cut(p, off, 32), cut(y, off, 32))
            for off in (np.random.default_rng(100 + k).integers(0, 33, (v.n, 2)) for k in range(5))
        ]
        got = doc['frames']['ALLPIX'][row]['crop32']['full']
        assert len(got['per_crop']) == 5
        for k, (ap, auc) in enumerate(own):
            assert (
                abs(got['per_crop'][k]['ap'] - ap) <= 1e-6 and abs(got['per_crop'][k]['keras_pr_auc'] - auc) <= 1e-9
            ), f'{row} crop seed {k}: {got["per_crop"][k]} vs {ap}, {auc}'
        for j, key in enumerate(('ap', 'keras_pr_auc')):
            vals = [o[j] for o in own]
            assert abs(got[key] - np.mean(vals)) <= 1e-9, f'{row} crop32 {key} is not the mean over the 5 crop seeds'
            assert min(abs(got[f'{key}_sd'] - np.std(vals, ddof=d)) for d in (0, 1)) <= 1e-9, f'{row} crop32 {key}_sd'
    yc = y.copy()
    yc[:, 32, 31] = -1
    for row in ['R5_ens'] + [f'R5_{s}' for s in seed_tags('R5')]:
        p = row_map(row, v, 'F64')
        cells = doc['frames']['ALLPIX'][row]
        for subset, idx in _subsets(v).items():
            full, noc = cells['full64'][subset], cells['full64_nocentre'][subset]
            ap, auc = _allpix(p[idx], yc[idx])
            assert (
                abs(noc['ap'] - ap) <= 1e-6 and abs(noc['keras_pr_auc'] - auc) <= 1e-9
            ), f'{row}/{subset}: full64_nocentre is not "pixel (32,31) masked"'
            assert full['n_pos'] - noc['n_pos'] == int(
                (y[idx][:, 32, 31] == 1).sum()
            ), f'{row}/{subset}: masked positives'
            assert noc['ap'] < full['ap'], f'{row}/{subset}: dropping the centre pixel did not lower AP'
            assert close(full['base_rate'], (y[idx] == 1).sum() / (y[idx] != -1).sum(), 1e-12)


def test_e43_rows_ensemble_contrasts(tmp_path_factory, p6val):
    from src.metrics import ap_pooled
    doc, _ = _rerun_allpix(tmp_path_factory)
    v, y = p6val, p6val.y
    frozen, contrasts = frozen_rows()
    frames, cons, subsets = layout(doc)
    assert {f: r for f, r in frames.items() if r} == {'ALLPIX': frozen['ALLPIX']}, f'ALLPIX rows / crops: {frames}'
    assert cons == {c for c in contrasts if c.startswith('ALLPIX')} and subsets == {'confirm', 'full'}
    ens = np.mean([load_map('R5', s) for s in seed_tags('R5')], 0)
    for subset, idx in _subsets(v).items():
        got = doc['frames']['ALLPIX']['R5_ens']['full64'][subset]['ap']
        assert (
            abs(got - ap_pooled(ens[idx], y[idx])) <= 1e-6
        ), f'R5_ens/{subset} is not the probability mean of five seeds'
        for pair in ('R6-R5', 'R7-R6', 'R7-R7b'):
            a, b = pair.split('-')
            c = doc['contrasts'][f'ALLPIX:full64:{pair}'][subset]
            own = [
                ap_pooled(load_map(a, s)[idx], y[idx]) - ap_pooled(load_map(b, s)[idx], y[idx]) for s in seed_tags(a)
            ]
            assert (
                len(c['seeds']) == 5 and np.abs(np.subtract(c['per_seed'], own)).max() <= 1e-6
            ), f'ALLPIX:full64:{pair}/{subset}: per_seed'
            assert c['lo'] <= c['delta'] <= c['hi'] and abs(c['delta'] - np.mean(own)) <= 2e-3


def test_e43_published_and_meta(tmp_path_factory):
    doc, _ = _rerun_allpix(tmp_path_factory)
    assert doc['meta']['published'] == PUBLISHED, doc['meta']['published']
    assert doc['meta']['split'] == 'val' and doc['meta']['list'] == 'P6-TEST-ROWS-v2' and doc['meta'].get('git_sha')


def test_e43_needs_no_final_member(tmp_path_factory):
    """the ALLPIX run opens no bandhv / cr25_A map; once val.json is committed, its
    ALLPIX frame and contrasts are this rerun"""
    doc, opened = _rerun_allpix(tmp_path_factory)
    hits = sorted({p for p in opened if 'climb/runs' in p})
    assert not hits, f'--frames ALLPIX opened {hits[:5]}'
    assert any(p.endswith('probs_val.npy') for p in opened), 'audit log saw no map being opened'
    final = P6DIR / 'final' / 'val.json'
    if final.exists():
        committed = load_json(final)
        diff = json_diff(committed['frames']['ALLPIX'], doc['frames']['ALLPIX'], tol=1e-12)
        diff += json_diff(
            {k: c for k, c in committed['contrasts'].items() if k.startswith('ALLPIX')}, doc['contrasts'], tol=1e-12
        )
        assert not diff, 'committed val.json ALLPIX differs from the rerun:\n' + '\n'.join(diff[:15])
