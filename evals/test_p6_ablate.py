"""E-P6-30 (C-1): the channel-group permutation ablation measures what it claims. The committed artifact is
checked for its design and against the pinned best-epoch ensembles; a 96-tile CPU rerun is reproduced by the
independent permutation and inference implementation (D-033)."""
import numpy as np

from helpers import (ABL_GROUPS, P6DIR, P6_DIRS, ROOT, artifact, ens_map, infer_states, load_json, member_dir, once,
                     p6_run, pdf_pages, pinned, seed_tags)

FRAMES = {'R5': 'F64', 'cr25_A': 'W48'}
BEST = {'R5': 'R5:F64', 'cr25_A': 'cr25_A:best:W48'}
N = 96


@once
def _committed():
    pinned()
    return load_json(artifact(P6DIR / 'ablation' / 'ablation.json'))


@once
def _rerun(tmp_path_factory):
    pinned()
    artifact(ROOT / 'scripts' / 'p6_ablate.py')
    out = tmp_path_factory.mktemp('p6_ablate')
    p6_run(
        'scripts.p6_ablate',
        ['--tiles', N, '--reps', 1, '--groups', 'fire,wind,covariates', '--out', out, '--figs', out],
        timeout=900,
    )
    return load_json(artifact(out / 'ablation.json')), out


def test_e30_design():
    doc = _committed()
    groups = doc['meta']['groups']
    assert {g: sorted(c) for g, c in groups.items()} == {**ABL_GROUPS, 'covariates': list(range(11))}, groups
    base = sorted(c for g, ch in groups.items() if g != 'covariates' for c in ch)
    assert base == list(range(12)), 'the seven base groups do not partition channels 0..11'
    assert doc['meta']['reps'] == 5 and doc['meta']['kind'] == 'best' and doc['meta']['split'] == 'val_confirm'
    assert sorted(doc['rows']) == sorted(FRAMES) and {k: r['frame'] for k, r in doc['rows'].items()} == FRAMES
    for name, row in doc['rows'].items():
        assert sorted(row['groups']) == sorted(groups), f'{name}: groups {sorted(row["groups"])}'
        assert all(len(g['band_ap']) == 5 for g in row['groups'].values()), f'{name}: not 5 reps per group'


def test_e30_reference_is_the_pinned_best_ensemble(p6val):
    doc, ref = _committed(), pinned()
    from src import p6 as P6
    for name, frame in FRAMES.items():
        row = doc['rows'][name]
        assert (
            abs(row['ref']['band_ap'] - row['ref_stored_ap']) <= 5e-4
        ), f'{name}: re-inferred {row["ref"]["band_ap"]} vs stored {row["ref_stored_ap"]}'
        own = p6val.ap(ens_map(name, 'val', 'best'), frame)
        assert (
            abs(row['ref_stored_ap'] - own) <= 1e-6 and abs(own - p6val.ap(P6.ens(name, 'val', 'best'), frame)) <= 1e-9
        )
        assert (
            abs(row['ref_stored_ap'] - ref['ref'][BEST[name]]) <= 1e-6
        ), f'{name}: ref_stored_ap is not ref.json {BEST[name]}'


def _own_ap(v, name, x, idx):
    """band AP of the five best-epoch members' probability mean on inputs x, against the unpermuted target"""
    from src.metrics import ap_pooled
    members = [member_dir(name, s) for s in seed_tags(name)]
    p = np.mean([infer_states(m, x, 'best')[0] for m in members], 0)
    return ap_pooled(p, v.target(FRAMES[name])[idx])


def test_e30_wind_rep0_reproduced(tmp_path_factory, p6val):
    """own permutation default_rng(1000), own swap of channels 5 and 8, src.train64.predict, probability mean"""
    rerun, _ = _rerun(tmp_path_factory)
    v = p6val
    assert rerun['meta']['reps'] == 1
    for name, frame in FRAMES.items():
        xs = v.frame(frame)['x'][v.C]
        idx, x0 = v.C[:N], xs[:N]
        row = rerun['rows'][name]
        assert sorted(row['groups']) == ['covariates', 'fire', 'wind']
        assert (
            abs(row['ref']['band_ap'] - _own_ap(v, name, x0, idx)) <= 5e-4
        ), f'{name}: unpermuted reference on the first {N} val_confirm tiles'
        # the contract leaves open whether --tiles restricts before or after the permutation is drawn: accept both
        own = {}
        for label, n_perm in (('permutation of the subset', N), ('permutation of val_confirm', len(v.C))):
            perm = np.random.default_rng(1000).permutation(n_perm)[:N]
            xp = x0.copy()
            xp[:, [5, 8]] = xs[perm][:, [5, 8]]
            changed = np.flatnonzero((xp != x0).any((0, 2, 3)))
            assert changed.tolist() == [5, 8], f'independent permutation touched channels {changed}'
            own[label] = _own_ap(v, name, xp, idx)
        got = row['groups']['wind']['band_ap'][0]
        assert min(abs(got - o) for o in own.values()) <= 5e-4, f'{name}: wind rep 0 {got} vs independent {own}'
        assert (
            row['groups']['fire']['band_ap'][0] < row['ref']['band_ap'] - 0.05
        ), f'{name}: permuting today\'s fire barely hurts on the subset'


def test_e30_science():
    doc = _committed()
    for name, row in doc['rows'].items():
        ref = row['ref']['band_ap']
        for g, r in row['groups'].items():
            assert (
                abs(r['delta_mean'] - (np.mean(r['band_ap']) - ref)) <= 1e-9
            ), f'{name}/{g}: delta_mean is not mean(band_ap) - ref'
            sd = [np.std(r['band_ap']), np.std(r['band_ap'], ddof=1)]
            assert min(abs(r['delta_sd'] - s) for s in sd) <= 1e-9, f'{name}/{g}: delta_sd {r["delta_sd"]}'
        assert row['groups']['fire']['delta_mean'] < -0.10, f'{name}: fire delta {row["groups"]["fire"]["delta_mean"]}'
        # reported, not failing: the composite should hurt at least as much as any single non-fire group
        cov = row['groups']['covariates']['delta_mean']
        worse = {
            g: round(r['delta_mean'], 4)
            for g, r in row['groups'].items()
            if g not in ('fire', 'covariates') and r['delta_mean'] < cov
        }
        print(f'\n{name}: covariates delta {cov:+.4f}; single non-fire groups that hurt more: {worse or "none"}')


def test_e30_figure(tmp_path_factory):
    pinned()
    assert pdf_pages(artifact(P6DIR / 'figs' / 'fig_ablation.pdf')) >= 1
    _, out = _rerun(tmp_path_factory)
    artifact(out / 'fig_ablation.pdf')
