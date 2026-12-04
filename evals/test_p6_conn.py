"""E-P6-10 (A-1): every spotting-filtered (conn) run is scored on both label sets and Table 3 is intact.
E-P6-11 (A-2): the 2x2 {original, conn} models x {original, conn} val labels separates the model effect from
the label effect, with seed-paired fire-cluster intervals and the pre-fixed reading."""
import numpy as np

from helpers import P6DIR, ROOT, artifact, close, json_diff, load_json, once, p6_run

ROWS = ['R3', 'R4', 'R5', 'R5s', 'R6', 'R7', 'R7b', 'R11']
VARIANTS = ['main', 'centre', 'km3', 'connected']
KEYS = [
    'band_ap',
    'f1',
    'recall_top10',
    'recall_top20',
    'prec_at_r80',
    'dir_median_deg',
    'dir_within45',
    'top1',
    'top2',
    'dist_mae_km',
    'dist_mae_head_km',
]  # scripts/spread_eval.py KEYS
CELLS = {'cc': ('conn/runs', 'conn'), 'co': ('conn/runs', 'orig'), 'oc': ('runs', 'conn')}   # cell -> (models, labels)
TABLE3 = ROOT / 'reports' / 'spread' / 'val_rows.json'


def _seeds(runs, row):
    return sorted(p.parent.name for p in (ROOT / runs / row).glob('s*/probs_val.npy'))


def _map(runs, row, seed):
    return np.load(ROOT / runs / row / seed / 'probs_val.npy').astype(np.float32)


@once
def _cells():
    cells = {c: load_json(artifact(P6DIR / 'conn' / c / 'val_rows.json')) for c in CELLS}
    cells['oo'] = load_json(TABLE3)
    return cells


# ---- E-P6-10 --------------------------------------------------------------------------------------

def test_e10_rows_complete():
    cells = _cells()
    on_disk = sorted(p.name for p in (ROOT / 'conn' / 'runs').iterdir() if any(p.glob('s*/probs_val.npy')))
    assert on_disk == sorted(ROWS)
    assert sum(len(_seeds('conn/runs', r)) for r in ROWS) == 27
    for cell, (runs, _) in CELLS.items():
        ens_rows = []
        for row in ROWS:
            seeds = _seeds(runs, row)
            assert row in cells[cell], f'{cell}: row {row} missing'
            want = seeds + (['ens'] if len(seeds) > 1 else [])
            assert sorted(cells[cell][row]) == sorted(want), f'{cell}/{row}: {sorted(cells[cell][row])}, on disk {want}'
            ens_rows += [row] * (len(seeds) > 1)
            for seed, entry in cells[cell][row].items():
                assert sorted(entry) == sorted(VARIANTS), f'{cell}/{row}/{seed}: variants {sorted(entry)}'
                for variant in VARIANTS:
                    assert sorted(entry[variant]) == ['confirm', 'full']
                    for split in ('full', 'confirm'):
                        missing = [k for k in KEYS + ['thr', 'base_rate'] if k not in entry[variant][split]]
                        assert not missing, f'{cell}/{row}/{seed}/{variant}/{split}: no {missing}'
        assert len(ens_rows) == 6, f'{cell}: ensembles for {ens_rows}'
    assert (
        not set(cells['oc']) - set(ROWS) - {'B_dist', 'B_downwind', 'B_downwind_upslope'}
    ), 'oc holds rows outside the 8 conn row ids'


def test_e10_recompute_proves_models_and_labels(p6val, p6conn):
    """band AP, F1 and recall_top20 from the member maps and the label set each cell claims (1e-6)"""
    cells = _cells()
    from src import spread as S
    from src.metrics import ap_pooled
    assert np.array_equal(p6val.x, p6conn.x), 'conn val inputs differ from the original'
    C, Sr = p6val.C, p6val.S
    bad, seen = [], {}
    for cell, (runs, labels) in CELLS.items():
        t = (p6conn if labels == 'conn' else p6val).target('F64', 'centre')
        for row, seed in (('R5', 's0'), ('R5', 'ens'), ('R7', 's3'), ('R4', 's0')):
            p = np.mean([_map(runs, row, s) for s in _seeds(runs, row)], 0) if seed == 'ens' else _map(runs, row, seed)
            thr = S.f1_threshold(p[Sr], t[Sr])
            own = dict(
                band_ap=ap_pooled(p[C], t[C]),
                f1=S.f1_at(p[C], t[C], thr),
                recall_top20=S.budget_recall(p[C], t[C], 0.2),
                thr=thr,
            )
            got = cells[cell][row][seed]['centre']['confirm']
            bad += [
                f'{cell}/{row}/{seed}/{k}: file {got[k]} independent {own[k]}'
                for k in own
                if not close(got[k], own[k], 1e-6)
            ]
            seen[cell, row, seed] = own['band_ap']
    assert not bad, '\n'.join(bad)
    # the three cells are three different things: a swapped label set or run directory cannot pass above
    assert (
        abs(seen['cc', 'R5', 's0'] - seen['co', 'R5', 's0']) > 1e-3
        and abs(seen['cc', 'R5', 's0'] - seen['oc', 'R5', 's0']) > 1e-4
    )


def test_e10_ensemble_is_probability_mean():
    """R5 ens is scored from the mean of five member maps; the mean of the five member APs is another number"""
    cells = _cells()
    for cell in ('cc', 'co'):
        r = cells[cell]['R5']
        seed_mean = np.mean([r[s]['centre']['confirm']['band_ap'] for s in r if s != 'ens'])
        assert (
            abs(r['ens']['centre']['confirm']['band_ap'] - seed_mean) > 1e-4
        ), f'{cell}: R5 ens equals the mean of the seed APs'


def test_e10_table3_untouched():
    assert abs(load_json(TABLE3)['R5']['ens']['centre']['confirm']['band_ap'] - 0.2536) <= 1e-4


def test_e10_baselines_on_original_labels_equal_table3():
    cells = _cells()
    for row in ('B_dist', 'B_downwind', 'B_downwind_upslope'):
        assert row in cells['co'], f'co: {row} missing'
        diff = json_diff(cells['co'][row], cells['oo'][row], tol=1e-6)
        assert not diff, f'co {row} differs from Table 3 (same labels, same train fit):\n' + '\n'.join(diff[:10])


# ---- E-P6-11 --------------------------------------------------------------------------------------

@once
def _committed():
    return load_json(artifact(P6DIR / 'conn' / 'compare.json'))


@once
def _rerun(tmp_path_factory):
    artifact(ROOT / 'scripts' / 'p6_conn.py')
    out = tmp_path_factory.mktemp('p6_conn')
    p6_run('scripts.p6_conn', ['--out', out], timeout=900)
    assert (out / 'compare.md').exists(), 'compare.md not written'
    return load_json(artifact(out / 'compare.json'))


def test_e11_rerun_equals_committed(tmp_path_factory):
    committed, rerun = _committed(), _rerun(tmp_path_factory)
    for doc in (committed, rerun):
        assert doc['meta'].get('git_sha') and doc['meta'].get('cmd'), 'meta.git_sha / meta.cmd missing'
    diff = json_diff(committed, rerun, tol=0, skip=('meta',))
    assert not diff, 'rerun differs from the committed compare.json:\n' + '\n'.join(diff[:15])


def test_e11_label_facts(p6val, p6conn):
    committed = _committed()
    yo, yc = p6val.y, p6conn.y
    changed = yo != yc
    assert np.array_equal(p6val.x, p6conn.x)
    assert ((yo[changed] == 1) & (yc[changed] == -1)).all(), 'conn labels differ from the original other than 1 -> -1'
    stats = load_json(ROOT / 'conn' / 'data' / 'filter_stats.json')['val']
    assert int(changed.sum()) == stats['spotting'] == 25662 and int((yo == 1).sum()) == stats['positives'] == 102594
    lab = committed['labels']
    assert lab['n_changed'] == 25662 and lab['n_pos_orig'] == 102594 and lab['n_pos_conn'] == 102594 - 25662
    assert lab['only_pos_to_unknown'] is True
    assert lab['n_tiles'] in (1877, int(changed.any((1, 2)).sum())), f'n_tiles {lab["n_tiles"]}'
    for name, v in (('orig', p6val), ('conn', p6conn)):
        t = v.target('F64', 'centre')[v.C]
        own = dict(n_cand=int((t != -1).sum()), n_pos=int((t == 1).sum()))
        got = lab['band'][name]
        assert got['n_cand'] == own['n_cand'] and got['n_pos'] == own['n_pos'], f'band stats {name}: {got} vs {own}'
        assert close(got['base_rate'], own['n_pos'] / own['n_cand'], 1e-12)
    assert lab['band']['conn']['base_rate'] < lab['band']['orig']['base_rate']


def test_e11_cells_and_effects():
    """the four cell values of every row, variant and metric come from the cell files; effects are their differences"""
    committed, cells = _committed(), _cells()
    ens_rows = [r for r in ROWS if len(_seeds('conn/runs', r)) > 1]
    want = set(ROWS) | {f'{r} ens' for r in ens_rows}
    assert set(committed['rows']) == want and set(committed['effects']) == want
    bad = []
    for key in sorted(want):
        row, ens = key.removesuffix(' ens'), key.endswith(' ens')
        assert set(committed['rows'][key]) == set(VARIANTS), f'{key}: variants {sorted(committed["rows"][key])}'
        for variant in VARIANTS:
            got = committed['rows'][key][variant]
            assert set(KEYS + ['base_rate']) <= set(got), f'{key}/{variant}: metrics {sorted(got)}'
            for metric in KEYS + ['base_rate']:
                for cell in ('oo', 'oc', 'co', 'cc'):
                    seeds = ['ens'] if ens else [s for s in cells[cell][row] if s != 'ens']
                    own = float(np.mean([cells[cell][row][s][variant]['confirm'][metric] for s in seeds]))
                    if not close(got[metric][cell], own, 1e-9):
                        bad.append(f'{key}/{variant}/{metric}/{cell}: {got[metric][cell]} vs cell file {own}')
            ap, eff = got['band_ap'], committed['effects'][key][variant]
            own = dict(model_on_orig=ap['co'] - ap['oo'], model_on_conn=ap['cc'] - ap['oc'],
                       label_on_orig_model=ap['oc'] - ap['oo'], label_on_conn_model=ap['cc'] - ap['co'])
            assert set(eff) == set(own), f'{key}/{variant}: effects {sorted(eff)}'
            bad += [f'{key}/{variant}/{k}: {eff[k]} vs {own[k]}' for k in own if not close(eff[k], own[k], 1e-12)]
    assert not bad, '\n'.join(bad[:20])


def test_e11_r5_model_contrast_per_seed(p6val, p6conn):
    """conn-trained R5 minus original R5, read inside one label set: exact per-seed AP differences"""
    committed = _committed()
    from src.metrics import ap_pooled
    C = p6val.C
    seeds = _seeds('runs', 'R5')
    for labels, v in (('orig', p6val), ('conn', p6conn)):
        c = committed['contrasts'][f'{labels}:centre:conn/R5-orig/R5']
        t = v.target('F64', 'centre')[C]
        own = [ap_pooled(_map('conn/runs', 'R5', s)[C], t) - ap_pooled(_map('runs', 'R5', s)[C], t) for s in seeds]
        assert len(c['per_seed']) == 5 and len(c['seeds']) == 5
        assert (
            np.abs(np.subtract(c['per_seed'], own)).max() <= 1e-6
        ), f'{labels}: per_seed {c["per_seed"]} vs independent {own}'
        assert abs(c['delta'] - np.mean(own)) <= 1e-3 and c['lo'] <= c['delta'] <= c['hi']
        assert c['n_pos'] == sum(d > 0 for d in own) and 0 <= c['p'] <= 1


def test_e11_contrasts_present_and_reading():
    committed = _committed()
    cons = committed['contrasts']
    want = [
        f'{labels}:centre:conn/{r}-orig/{r}'
        for labels in ('orig', 'conn')
        for r in ('R5', 'R6', 'R7', 'R7b', 'R11', 'R5s')
    ]
    missing = [k for k in want if k not in cons]
    # conn models compared with each other on conn labels; either spelling of the key
    missing += [
        f'conn:centre:{a}-{b}'
        for a, b in (('R6', 'R5'), ('R7', 'R6'), ('R7', 'R7b'), ('R5s', 'R5'), ('R11', 'R5'))
        if f'conn:centre:{a}-{b}' not in cons and f'conn:centre:conn/{a}-conn/{b}' not in cons
    ]
    assert not missing, f'contrasts missing: {missing}'
    for k, c in cons.items():
        assert c['lo'] <= c['delta'] <= c['hi'] and len(c['per_seed']) == len(c['seeds']) >= 2, f'{k}: {c}'

    def reading(c):      # fixed before scoring
        if c['lo'] <= 0 <= c['hi'] or abs(c['delta']) < 0.008:
            return 'no effect'
        return 'helps' if c['delta'] > 0 else 'hurts'

    r = committed['reading']
    assert r['R5_model_on_orig'] == reading(cons['orig:centre:conn/R5-orig/R5']), r
    assert r['R5_model_on_conn'] == reading(cons['conn:centre:conn/R5-orig/R5']), r
    assert '0.008' in r['rule']
    assert committed['meta']['headline'] == {'variant': 'centre', 'split': 'confirm'}
