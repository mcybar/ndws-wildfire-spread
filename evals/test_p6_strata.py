"""E-P6-20 (B-1): strata are an honest partition of val with edges chosen from train inputs alone, and the
per-stratum numbers are right. E-P6-21 (B-2): the wind-alignment contrast inside wind terciles, paired seeds.
bandhv is the retrained ensemble."""
import numpy as np

from helpers import (BOOT_KEYS, P6DIR, ROOT, artifact, close, data_path, ens_map, json_diff, load_json, load_map, once,
                     p6_run, pdf_pages, pinned, rule_map, sub)

COVS = ['wind', 'erc', 'pdsi', 'slope', 'fire_size', 'population']
MODELS = ['R5', 'B_downwind_upslope']
ROW_KEYS = ['bin', 'n_tiles', 'n_cand', 'n_pos', 'base_rate', 'band_ap', 'ap_lo', 'ap_hi', 'lift', 'recall_top20',
            'prec_at_r80', 'f1', 'dir_within45', 'dir_n', 'top1', 'n_grow']


def covariates(x):
    """tile covariates from inputs only, float64 means of the stored float16 rasters"""
    from src.data import tile_speed
    f = lambda c: x[:, c].astype(np.float64)
    return dict(wind=tile_speed(x).astype(np.float64), erc=f(9).mean((1, 2)), pdsi=f(1).mean((1, 2)),
                slope=np.hypot(*np.gradient(f(0), axis=(-2, -1))).mean((1, 2)),
                fire_size=(x[:, 11] == 1).sum((1, 2)).astype(np.float64), population=f(10).mean((1, 2)))


@once
def _train_cov():
    with np.load(data_path('train')) as d:
        return covariates(d['x'])                 # inputs only


@once
def _committed():
    pinned()
    return load_json(artifact(P6DIR / 'strata' / 'strata.json'))


@once
def _rerun(tmp_path_factory):
    pinned()
    artifact(ROOT / 'scripts' / 'p6_strata.py')
    out = tmp_path_factory.mktemp('p6_strata')
    p6_run('scripts.p6_strata', ['--models', ','.join(MODELS), '--out', out, '--figs', out, '--B', 200], timeout=900)
    return load_json(artifact(out / 'strata.json')), out


def _maps(v, rules):
    f = v.frame('F64')
    return {'R5': ens_map('R5'),
            'B_downwind_upslope': rule_map(rules, 'B_downwind_upslope', f['x'], f['geo'])}


def _tiles(doc, v, cov, b):
    return v.C[np.asarray(doc['bin'][cov])[v.C] == b]


# ---- E-P6-20 --------------------------------------------------------------------------------------

def test_e20_edges_come_from_train_inputs(p6val):
    doc, tr, va = _committed(), _train_cov(), covariates(p6val.x)
    assert sorted(doc['covariates']) == sorted(COVS) and doc['meta']['edges_from'] == 'train'
    q = lambda a: np.quantile(a, [1 / 3, 2 / 3])
    for cov in COVS:
        own, got = np.unique(q(tr[cov])), np.asarray(doc['covariates'][cov]['edges'], np.float64)
        assert len(got) == len(own), f'{cov}: {len(got)} edges, train terciles give {len(own)}'
        # terciles of train + val are the nearest wrong answer. The edge must sit well on the train side of it;
        # a quarter of the gap also absorbs covariates computed in the stored float16 (measured: under 0.1 of it)
        contaminated = np.unique(q(np.concatenate([tr[cov], va[cov]])))
        gap = np.abs(contaminated - own) if len(contaminated) == len(own) else np.zeros_like(own)
        tol = np.maximum(0.25 * gap, 1e-6 * np.abs(own))
        assert (
            np.abs(got - own) <= tol
        ).all(), f'{cov}: edges {got.tolist()} vs train terciles {own.tolist()} (train+val: {contaminated.tolist()})'
        counts = doc['covariates'][cov]['train_counts']
        assert len(counts) == len(own) + 1 and sum(counts) == 14979
        near = (
            int((np.abs(tr[cov][:, None] - got[None]) <= 1e-3 * np.abs(got[None])).sum()) if cov != 'fire_size' else 0
        )
        own_counts = np.bincount(np.digitize(tr[cov], got), minlength=len(got) + 1)
        assert np.abs(own_counts - counts).max() <= near, f'{cov}: train_counts {counts} vs {own_counts.tolist()}'


def test_e20_bins_partition_val(p6val):
    """every val tile has one bin per covariate, and the bin is the contract formula digitised with the stated
    edges (all tiles; ties of the float covariates within 1e-3 of an edge are left out)"""
    doc, v, va = _committed(), p6val, covariates(p6val.x)
    for cov in COVS:
        edges = np.asarray(doc['covariates'][cov]['edges'], np.float64)
        b = np.asarray(doc['bin'][cov])
        assert (
            b.shape == (1877,) and b.dtype.kind == 'i' and set(np.unique(b)) <= set(range(len(edges) + 1))
        ), f'{cov}: bins {np.unique(b)}'
        clear = (
            np.ones(1877, bool)
            if cov == 'fire_size'
            else (np.abs(va[cov][:, None] - edges[None]) > 1e-3 * np.abs(edges[None])).all(1)
        )
        own = np.digitize(va[cov], edges)
        wrong = np.flatnonzero((own != b) & clear)
        assert (
            clear.sum() >= 1800 and len(wrong) == 0
        ), f'{cov}: {len(wrong)} val tiles in another bin than the formula gives, e.g. {wrong[:5]}'
        counts = doc['covariates'][cov]['confirm_counts']
        assert counts == np.bincount(b[v.C], minlength=len(edges) + 1).tolist() and sum(counts) == 938
        assert min(counts) >= 0.05 * 938, f'{cov}: a bin holds under 5% of val_confirm: {counts}'


def test_e20_totals_and_overall(p6val, p6rules):
    doc, v, ref = _committed(), p6val, pinned()
    t = v.target()
    assert doc['meta']['split'] == 'val_confirm' and doc['meta']['variant'] == 'centre'
    assert sorted(doc['rows']) == sorted(MODELS) and sorted(doc['overall']) == sorted(MODELS)
    tot = dict(n_cand=int((t[v.C] != -1).sum()), n_pos=int((t[v.C] == 1).sum()))
    for cov in COVS:
        rows = doc['rows']['R5'][cov]
        assert [r['bin'] for r in rows] == list(range(len(doc['covariates'][cov]['edges']) + 1))
        assert all(set(ROW_KEYS) <= set(r) for r in rows), f'{cov}: row keys {sorted(rows[0])}'
        for k in tot:
            assert (
                sum(r[k] for r in rows) == tot[k]
            ), f'R5/{cov}: {k} over strata {sum(r[k] for r in rows)} vs band total {tot[k]}'
        assert [r['n_tiles'] for r in rows] == doc['covariates'][cov]['confirm_counts']
    assert abs(doc['overall']['R5']['band_ap'] - v.ap(ens_map('R5'))) <= 1e-6
    for model, p in _maps(v, p6rules).items():
        own = v.evaluate(p, 'F64', 'centre', v.C, v.thr(p))
        got = doc['overall'][model]
        keys = ['band_ap', 'base_rate', 'recall_top20', 'prec_at_r80', 'f1', 'thr', 'dir_within45', 'dir_n', 'top1']
        bad = [
            f'{model}/{k}: {got.get(k)} vs {own[k]}' for k in keys if k not in got or not close(got[k], own[k], 1e-6)
        ]
        assert (
            not bad
        ), 'overall metrics differ from the independent recompute (threshold from val_search):\n' + '\n'.join(bad)


def test_e20_strata_recompute(p6val, p6rules):
    """Recompute two strata per model: AP, base rate, lift, recall and dir_n; F1 uses the global threshold."""
    from src import spread as S
    doc, v = _committed(), p6val
    f, t = v.frame('F64'), v.target()
    bad = []
    for model, p in _maps(v, p6rules).items():
        thr = v.thr(p)
        for cov in COVS:
            for row in doc['rows'][model][cov]:
                idx = _tiles(doc, v, cov, row['bin'])
                if not close(row['f1'], S.f1_at(p[idx], t[idx], thr), 1e-9):
                    bad.append(
                        f'{model}/{cov}/{row["bin"]}: f1 {row["f1"]} is not F1 at the val_search threshold {thr}'
                    )
                if 'thr' in row and not close(row['thr'], thr, 1e-12):
                    bad.append(f'{model}/{cov}/{row["bin"]}: thr {row["thr"]} vs global {thr}')
        for cov, b in (('wind', len(doc['covariates']['wind']['edges'])), ('fire_size', 0)):
            idx = _tiles(doc, v, cov, b)
            e = S.evaluate(p[idx], f['y'][idx], f['prev'][idx], sub(f['geo'], idx), thr=thr, km=5, mask_centre=True)
            own = dict(
                band_ap=e['band_ap'],
                base_rate=e['base_rate'],
                lift=e['band_ap'] / e['base_rate'],
                recall_top20=e['recall_top20'],
                dir_n=e['dir_n'],
                n_tiles=len(idx),
                n_cand=int((t[idx] != -1).sum()),
                n_pos=int((t[idx] == 1).sum()),
                prec_at_r80=e['prec_at_r80'],
                dir_within45=e['dir_within45'],
                top1=e['top1'],
                n_grow=e['n_tiles'],
            )
            got = doc['rows'][model][cov][b]
            bad += [f'{model}/{cov}/{b}/{k}: {got[k]} vs {own[k]}' for k in own if not close(got[k], own[k], 1e-6)]
    assert not bad, '\n'.join(bad[:20])


def test_e20_intervals_and_B():
    doc = _committed()
    out = [
        f'{m}/{cov}/{r["bin"]}'
        for m in MODELS
        for cov in COVS
        for r in doc['rows'][m][cov]
        if not r['ap_lo'] <= r['band_ap'] <= r['ap_hi']
    ]
    assert not out, f'band_ap outside its interval: {out}'
    cmd = [str(c) for c in doc['meta']['cmd']]
    B = doc['meta'].get('B', int(cmd[cmd.index('--B') + 1]) if '--B' in cmd else 2000)
    assert B == 2000, f'committed strata.json used B={B}'
    assert doc['meta'].get('git_sha')


def test_e20_rerun_and_figure(tmp_path_factory):
    doc = _committed()
    rerun, out = _rerun(tmp_path_factory)
    diff = json_diff(doc, rerun, tol=1e-12, skip=('meta',) + BOOT_KEYS)
    assert not diff, 'rerun (B=200) differs from the committed strata.json outside the bootstrap fields:\n' + '\n'.join(
        diff[:15]
    )
    for fig in (artifact(P6DIR / 'figs' / 'fig_strata.pdf'), artifact(out / 'fig_strata.pdf')):
        assert pdf_pages(fig) == 1, f'{fig}: not a one-page PDF'
    assert (out / 'strata.md').exists()


# ---- E-P6-21 --------------------------------------------------------------------------------------

def _pair(a, b, idx):
    seeds = sorted(set(p.name for p in (ROOT / 'runs' / a).glob('s*') if (p / 'probs_val.npy').exists())
                   & set(p.name for p in (ROOT / 'runs' / b).glob('s*') if (p / 'probs_val.npy').exists()))
    return [load_map(a, s)[idx] for s in seeds], [load_map(b, s)[idx] for s in seeds]


def test_e21_keys_present():
    doc = _committed()
    nb = {cov: len(doc['covariates'][cov]['edges']) + 1 for cov in COVS}
    want = [f'{cov}:{b}:R5-B_downwind_upslope' for cov in COVS for b in range(nb[cov])]
    want += [f'wind:{b}:{pair}' for b in range(nb['wind']) for pair in ('R7-R6', 'R7-R7b', 'R5s-R5')]
    missing = [k for k in want if k not in doc['contrasts']]
    assert not missing, f'contrasts missing: {missing}'
    for k in want:
        c = doc['contrasts'][k]
        cov, b, _ = k.split(':')
        assert c['n_tiles'] == doc['covariates'][cov]['confirm_counts'][int(b)], f'{k}: n_tiles {c["n_tiles"]}'
        assert c['lo'] <= c['delta'] <= c['hi'] and 0 <= c['p'] <= 1, f'{k}: {c}'


def test_e21_wind_alignment_per_seed(p6val, p6rules):
    """R7-R6 inside each wind tercile: exact per-seed AP differences on that bin's val_confirm tiles"""
    from src.metrics import ap_pooled
    doc, v = _committed(), p6val
    t = v.target()
    for b in range(len(doc['covariates']['wind']['edges']) + 1):
        idx = _tiles(doc, v, 'wind', b)
        for pair, n in (('R7-R6', 5), ('R7-R7b', 5), ('R5s-R5', 2)):
            pa, pb = _pair(*pair.split('-'), idx)
            own = [ap_pooled(a, t[idx]) - ap_pooled(q, t[idx]) for a, q in zip(pa, pb)]
            c = doc['contrasts'][f'wind:{b}:{pair}']
            assert len(c['per_seed']) == n == len(own), f'wind:{b}:{pair}: {len(c["per_seed"])} seeds'
            assert (
                np.abs(np.subtract(c['per_seed'], own)).max() <= 1e-6
            ), f'wind:{b}:{pair}: per_seed {c["per_seed"]} vs independent {own}'
            assert abs(c['delta'] - np.mean(own)) <= 2e-3
    # two ensembles: one exact difference
    for cov, b in (('wind', 0), ('fire_size', 0), ('erc', len(doc['covariates']['erc']['edges']))):
        idx = _tiles(doc, v, cov, b)
        f = v.frame('F64')
        rule = rule_map(p6rules, 'B_downwind_upslope', f['x'], f['geo'])
        own = ap_pooled(ens_map('R5')[idx], t[idx]) - ap_pooled(rule[idx], t[idx])
        c = doc['contrasts'][f'{cov}:{b}:R5-B_downwind_upslope']
        assert (
            len(c['per_seed']) == 1 and abs(c['per_seed'][0] - own) <= 1e-6
        ), f'{cov}:{b}:R5-rule: {c["per_seed"]} vs {own}'


def test_e21_bins_add_up_to_the_pooled_contrast():
    """guards against a bin or label mix-up: the tile-weighted mean of the per-bin R7-R6 deltas is the pooled one"""
    doc = _committed()
    counts = doc['covariates']['wind']['confirm_counts']
    deltas = [doc['contrasts'][f'wind:{b}:R7-R6']['delta'] for b in range(len(counts))]
    pooled = load_json(ROOT / 'reports/spread/contrasts.json')['confirm:centre:R7-R6']['delta']
    assert (
        abs(np.average(deltas, weights=counts) - pooled) <= 0.01
    ), f'per-bin {deltas} (tiles {counts}) vs pooled {pooled}'


def test_e21_interval_reproduces_with_the_contract_seed(p6val):
    """B=2000, seed 0, fire groups of the stratum: P6.boot_delta (accepted by E-P6-00) gives the committed interval"""
    doc, v = _committed(), p6val
    from src import p6 as P6
    b = len(doc['covariates']['wind']['edges'])
    idx = _tiles(doc, v, 'wind', b)
    pa, pb = _pair('R7', 'R6', idx)
    own = P6.boot_delta(pa, pb, v.target()[idx], v.groups[idx])
    c = doc['contrasts'][f'wind:{b}:R7-R6']
    bad = [f'{k}: {c[k]} vs {own[k]}' for k in ('delta', 'lo', 'hi', 'p') if not close(c[k], own[k], 1e-9)]
    assert not bad, f'wind:{b}:R7-R6 does not reproduce with B=2000, seed=0: {bad}'
