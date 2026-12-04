import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from src.metrics import (ap_pooled, brier, dae, dae_chance, dae_summary,
                         ece, f1_opt_threshold, hist_ap, quantile_edges,
                         threshold_metrics, tile_hist, _annulus, _hist_ap)
from src.provenance import require_unseal


METRICS = ('ap_pooled', 'ap_new', 'f1_at_val_thr', 'precision', 'recall',
           'iou', 'area_ratio', 'ece', 'brier', 'dae_median_deg', 'dae_within45')
MAIN_ROWS = ('R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R7b', 'R8', 'R9_K4', 'R9_K8', 'R10a', 'R10b')

ARCH_ROWS = ('R11', 'R11s', 'R12', 'R12c', 'R12p', 'R13', 'R13n', 'R5s')
CONTROLS = {'R11': 'R11s', 'R12': 'R12p', 'R12c': 'R5', 'R13n': 'R13', 'R5': 'R5s'}


def _quick_row(row):
    return (row in ('R2b', 'R2s', 'R5_tta', 'R5_vflip') or row.startswith(('R5_rot', 'R5_flip'))
            or row.endswith(('_ens', '_temp')))


def _cohort(record, n, split):
    keep = np.ones(n, dtype=bool)
    if split == 'val' and record.get('metric_split') == 'val_confirm':
        ids = np.asarray(record.get('evaluation_indices', []))
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu'
                or np.any((ids < 0) | (ids >= n)) or len(np.unique(ids)) != len(ids)):
            raise ValueError('val_confirm requires distinct in-range evaluation_indices')
        keep[:] = False
        keep[ids] = True
    return keep


def _family(record, row):
    model = record.get('config', {}).get('model') or row
    return json.dumps([row, model] if row in ARCH_ROWS or _quick_row(row) else model, sort_keys=True)


def _score(p, y, new_y, thr):
    threshold = threshold_metrics(p, y, thr)
    growth = ap_pooled(p, new_y)
    return dict(ap_pooled=ap_pooled(p, y), ap_new=growth,
                f1_at_val_thr=threshold.pop('f1'), **threshold,
                ece=ece(p, y), brier=brier(p, y))


def _stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return dict(mean=float(values.mean()) if values.size else None,
                std=float(values.std(ddof=1)) if values.size > 1 else (0.0 if values.size else None),
                n=int(values.size))


def _mean_std(values):
    summary = _stats(values)
    return '—' if summary['mean'] is None else f"{summary['mean']:.4f} ± {summary['std']:.4f}"


def _latex(text):
    text = str(text).replace('\\', r'\textbackslash{}')
    for a, b in (('_', r'\_'), ('%', r'\%'), ('&', r'\&'), ('#', r'\#'), ('$', r'\$')):
        text = text.replace(a, b)
    return text.replace('±', r'$\pm$').replace('Δ', r'$\Delta$').replace('—', '--').replace('−', r'$-$')


def _write_table(out, name, note, headers, rows):
    md = '\n'.join([note, '', '| '+' | '.join(headers)+' |',
                    '| '+' | '.join(['---']*len(headers))+' |',
                    *['| '+' | '.join(map(str, row))+' |' for row in rows]])+'\n'
    tex = '\n'.join(['% '+note, r'\begin{tabular}{'+'l'*len(headers)+'}', r'\hline',
                     ' & '.join(map(_latex, headers))+r' \\', r'\hline',
                     *[' & '.join(map(_latex, row))+r' \\' for row in rows],
                     r'\hline', r'\end{tabular}'])+'\n'
    (out/f'{name}.md').write_text(md)
    (out/f'{name}.tex').write_text(tex)


def _draws(a, b, groups, B, seed, fraction=False):
    # plan 5.4: one group draw shared by all fixed, paired seed ids
    a, b = np.asarray(a), np.asarray(b)
    if np.array_equal(a, b):
        return 0., np.zeros(B), np.zeros(len(a))
    _, index = np.unique(groups, return_inverse=True)
    n_groups = int(index.max())+1
    h = np.stack((a, b), axis=1).swapaxes(0, 2)
    grouped = np.zeros((n_groups, *h.shape[1:]), dtype=float)
    np.add.at(grouped, index, h)
    rng = np.random.default_rng(seed)
    draws = []
    def stat(counts):
        if fraction:
            return np.divide(counts[..., 0], counts[..., 1],
                             out=np.full(counts.shape[:-1], np.nan), where=counts[..., 1] > 0)
        return _hist_ap(counts)
    point = stat(grouped.sum(axis=0))
    for start in range(0, B, 32):
        weights = rng.multinomial(n_groups, np.full(n_groups, 1/n_groups), size=min(32, B-start))
        counts = (weights @ grouped.reshape(n_groups, -1)).reshape(len(weights), *grouped.shape[1:])
        value = stat(counts)
        draws.append(np.mean(value[:, 0]-value[:, 1], axis=1))
    per_seed = point[0]-point[1]
    return np.mean(per_seed), np.concatenate(draws), per_seed


def _interval(point, samples, alpha=.05, pvalue=False):
    dropped = int(np.count_nonzero(~np.isfinite(samples)))
    samples = samples[np.isfinite(samples)]
    if samples.size == 0 or not np.isfinite(point):
        return dict(delta=None, lo=None, hi=None, n_resamples=0, dropped_resamples=dropped)
    lo, hi = np.quantile(samples, [alpha/2, 1-alpha/2])
    result = dict(
        delta=float(point), lo=float(lo), hi=float(hi), n_resamples=int(samples.size), dropped_resamples=dropped
    )
    if pvalue:
        result['p'] = float(min(1, 2*min(np.mean(samples <= 0), np.mean(samples >= 0))))
    return result


def _comparison(records, row, reference, groups, B, seed, mask=None, kind='hist', pvalue=False):
    paired = sorted(set(records.get(row, {})) & set(records.get(reference, {})))
    if not paired or (mask is not None and not np.any(mask)):
        return None
    keep = np.logical_and.reduce([records[r][s]['eligible'] for r in (row, reference) for s in paired])
    if mask is not None:
        keep &= mask
    if not keep.any():
        return None
    a, b = [], []
    for sid in paired:
        for target, rid in ((a, row), (b, reference)):
            run = records[rid][sid]
            values = run[kind]
            target.append(values[keep])
    selected = np.asarray(groups)[keep]
    point, samples, deltas = _draws(a, b, selected, B, seed, fraction=kind.endswith('direction'))
    if kind == 'hist' and mask is None:
        if keep.all():
            deltas = np.array([records[row][s]['metrics']['ap_pooled']-
                               records[reference][s]['metrics']['ap_pooled'] for s in paired])
        else:
            deltas = np.array(
                [
                    ap_pooled(records[row][s]['p'][keep], records[row][s]['y'][keep])
                    - ap_pooled(records[reference][s]['p'][keep], records[reference][s]['y'][keep])
                    for s in paired
                ]
            )
        point = deltas.mean()
    result = _interval(point, samples, pvalue=pvalue)
    result.update(
        n_tiles=int(keep.sum()),
        tile_indices=np.flatnonzero(keep).tolist(),
        seeds=paired,
        per_seed={str(s): float(d) for s, d in zip(paired, deltas)},
    )
    return result, samples


def _ci(result):
    if result is None or result['delta'] is None:
        return '—'
    return f"{result['delta']:+.4f} [{result['lo']:+.4f}, {result['hi']:+.4f}]"


def _verdict(comparisons, cluster_available):
    a = comparisons.get('R7', {}).get('R6')
    b = comparisons.get('R7', {}).get('R7b')
    complete = (cluster_available and a is not None and b is not None and
                a['seeds'] == b['seeds'] == [0, 1, 2, 3, 4])
    if not complete:
        return dict(tag='primary', tier=None, status='pending: requires fire groups and paired seeds 0–4 on R6/R7/R7b')
    def confirmed(c):
        return c['delta'] >= .010 and min(c['per_seed'].values()) > 0 and c['lo'] > 0
    flips = sum(d <= 0 for d in a['per_seed'].values())
    suggestive = (a['delta'] > 0 and a['lo'] > 0 and
                  flips <= 1 and b['lo'] > 0)
    tier = 'confirmed' if confirmed(a) and confirmed(b) else ('suggestive' if suggestive else 'null')
    return dict(tag='primary', tier=tier, status='complete', mei=.010)


def _strata(x, y):
    speed = x[:, 8].mean(axis=(1, 2), dtype=np.float64)
    ndvi = x[:, 2].mean(axis=(1, 2), dtype=np.float64)
    size = (x[:, 11] == 1).sum(axis=(1, 2))
    new = ((y == 1) & (x[:, 11] == 0)).sum(axis=(1, 2))
    growing = new >= 5
    masks, cuts = {}, {}
    for name, values in (('wind', speed), ('NDVI', ndvi)):
        cuts[name] = np.quantile(values, [1/3, 2/3]).tolist()
        idx = np.searchsorted(cuts[name], values, side='right')
        for k, label in enumerate(('low', 'middle', 'high')):
            masks[f'{name}_{label}'] = idx == k
    population = x[:, 10].mean(axis=(1, 2), dtype=np.float64)
    masks.update(population_zero=population == 0, population_positive=population > 0,
                 fire_0=size == 0, fire_1_5=(size >= 1) & (size <= 5),
                 fire_6_20=(size >= 6) & (size <= 20), fire_21_100=(size >= 21) & (size <= 100),
                 fire_over100=size > 100, growing=growing, shrinking=~growing)
    return masks, cuts


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def make_tables(root=None, split='val', runs_dir=None, data_dir=None,
                out_dir=None, groups=None, B=2000, seed=0, nbins=1024, n_perm=200):
    root = Path(root or os.environ.get('NDWS_ROOT', '.'))
    runs_dir = Path(runs_dir) if runs_dir is not None else root/'runs'
    data_dir = (Path(data_dir) if data_dir is not None else root/'data').resolve()
    data_path = (data_dir/f'ndws_{split}.npz').resolve()
    require_unseal(split, root)
    out = Path(out_dir) if out_dir is not None else root/'reports'/'matrix'/'tables'
    records = {}
    for path in sorted(runs_dir.glob('*/s*/metrics.json')):
        if (path.parent/f'probs_{split}.npy').exists():
            record = json.loads(path.read_text())
            row, sid = path.parent.parent.name, int(path.parent.name[1:])
            records.setdefault(row, {})[sid] = dict(path=path.parent, record=record, family=_family(record, row))
    if split == 'test':
        text = (root/'docs'/'DECISIONS.md').read_text()
        nominated = {r for line in text.splitlines()
                     if line.startswith(('TEST-NOMINATE:', 'TEST-UNSEAL:'))
                     for r in re.findall(r'[A-Za-z][A-Za-z0-9_]*',
                         line.split(':', 1)[1] if line.startswith('TEST-NOMINATE:')
                         else ' '.join(re.findall(r'rows=([A-Za-z0-9_,]+)', line)))
                     if r in ARCH_ROWS or _quick_row(r)}
        if len(nominated) > 2:
            raise SystemExit('test protocol permits at most 2 nominated exploratory test rows')
        records = {r: v for r, v in records.items()
                   if (r not in ARCH_ROWS and not _quick_row(r)) or r in nominated}
    if not records:
        raise SystemExit(f'no completed {split} runs in {runs_dir}')
    with np.load(data_path) as data:
        x, y = data['x'], data['y']
    prev = x[:, 11]
    group_path = Path(groups) if groups is not None else data_dir/'splits'/f'groups_{split}.json'
    cluster = json.loads(group_path.read_text()) if group_path.exists() else None
    if groups is not None and cluster is None:
        raise ValueError(f'group file missing: {group_path}')
    if cluster is not None and len(cluster) != len(y):
        raise ValueError('group ids must match prediction tile order and count')
    units = np.asarray(cluster) if cluster is not None else np.arange(len(y))
    unit = 'fire-group cluster' if cluster is not None else 'tile (A3 groups unavailable; singleton fallback)'
    masks, cuts = _strata(x, y)
    windy = masks['wind_high']
    annulus_mask = _annulus(prev, 10)
    new_y = np.where(annulus_mask & (y != -1), y, -1)
    out.mkdir(parents=True, exist_ok=True)
    families = sorted({r['family'] for seeds in records.values() for r in seeds.values()})
    edges = {}
    for family in families:
        tag = hashlib.sha256(f'{family}:{nbins}'.encode()).hexdigest()[:12]
        path = out/f'val_edges_{tag}.npy'
        if path.exists():
            edges[family] = np.load(path)
        else:
            members = [r for seeds in records.values() for r in seeds.values() if r['family'] == family]
            with np.load(data_dir/'ndws_val.npz') as data:
                observed = data['y'] != -1
            pooled = np.concatenate([np.load(r['path']/'probs_val.npy', mmap_mode='r')[
                observed & _cohort(r['record'], len(observed), 'val')[:, None, None]] for r in members])
            edges[family] = quantile_edges(pooled, nbins)
            np.save(path, edges[family])
    max_error = 0.
    for row, seeds in records.items():
        for sid, run in seeds.items():
            p = np.load(run['path']/f'probs_{split}.npy', mmap_mode='r')
            if p.shape != y.shape:
                raise ValueError(f'{row}/s{sid}: predictions must match original-frame labels')
            eligible = _cohort(run['record'], len(y), split)
            if row.endswith('_temp') and split == 'val' and run['record'].get('metric_split') != 'val_confirm':
                raise ValueError(f'{row}/s{sid}: temperature rows require metric_split=val_confirm')
            run.update(eligible=eligible, p=p, y=y)
            run_y = np.where(eligible[:, None, None], y, -1)
            run_new_y = np.where(eligible[:, None, None], new_y, -1)
            val = run['record'].get('val', {})
            if 'thr' in val:
                thr = val['thr']
            elif split == 'val' and run['record'].get('metric_split') != 'val_confirm':
                thr = f1_opt_threshold(p, run_y)
            else:
                raise ValueError(f'{row}/s{sid}: missing validation threshold; cannot tune on test or val_confirm')
            run['metrics'] = dict(_score(p, run_y, run_new_y, thr), thr=float(thr))
            run['angles'] = dae(p, run_y, prev, annulus_mask=annulus_mask)
            run['hist'] = tile_hist(p, run_y, edges[run['family']])
            run['new_hist'] = tile_hist(p, run_new_y, edges[run['family']])
            error = abs(hist_ap(run['hist'])-run['metrics']['ap_pooled'])
            max_error = max(max_error, error)
            if error > 1e-3:
                raise ValueError(f'{row}/s{sid}: histogram AP error {error:.6f} exceeds 1e-3; refine validation bins')
    core = [r for row, seeds in records.items() if row not in ARCH_ROWS and not _quick_row(row) for r in seeds.values()]
    defined = (np.logical_and.reduce([np.isfinite(r['angles']) for r in core])
               if core else np.ones(len(y), dtype=bool))
    secondary_seeds = sorted(set(records.get('R6', {})) & set(records.get('R7', {})))
    secondary_defined = (np.logical_and.reduce([np.isfinite(records[r][sid]['angles'])
                         for sid in secondary_seeds for r in ('R6', 'R7')])
                         if secondary_seeds else np.zeros(len(y), dtype=bool))
    rows_json = {}
    strata_json = []
    for row, seeds in records.items():
        for run in seeds.values():
            p = np.load(run['path']/f'probs_{split}.npy', mmap_mode='r')
            run_defined = defined & run['eligible'] & np.isfinite(run['angles'])
            summary = dae_summary(run['angles'], mask=run_defined)
            run['metrics'].update(dae_median_deg=summary['median_deg'], dae_within45=summary['within45'])
            run['direction'] = np.stack(
                ((run['angles'] <= np.pi / 4 + 1e-12) & run_defined, run_defined), axis=1
            ).astype(int)
            run['secondary_direction'] = np.stack(((run['angles'] <= np.pi/4+1e-12) & secondary_defined,
                                                    secondary_defined), axis=1).astype(int)
            # mask both vectors before the permutation so every model uses the same tiles
            chance_y = np.where(run_defined[:, None, None], y, -1)
            run['chance'] = dae_chance(p, chance_y, prev, n_perm=n_perm, seed=seed,
                                       annulus_mask=annulus_mask)
            windy_y = np.where(windy[:, None, None], chance_y, -1)
            run['chance_windy'] = dae_chance(p, windy_y, prev, n_perm=n_perm, seed=seed,
                                             annulus_mask=annulus_mask)
        tag = 'exploratory'
        rows_json[row] = dict(
            tag=tag,
            seeds=sorted(seeds),
            metric_split=(seeds[next(iter(seeds))]['record'].get('metric_split', split) if split == 'val' else split),
            evaluation_indices={str(s): np.flatnonzero(r['eligible']).tolist() for s, r in seeds.items()},
            metrics={k: dict(_stats([r['metrics'][k] for r in seeds.values()]), tag='exploratory') for k in METRICS},
            per_seed={str(s): r['metrics'] for s, r in seeds.items()},
            dae_chance=_stats([r['chance'] for r in seeds.values()]),
            dae_chance_windy=_stats([r['chance_windy'] for r in seeds.values()]),
        )
        row_cohort = np.logical_and.reduce([r['eligible'] for r in seeds.values()])
        for name, mask in masks.items():
            mask = mask & row_cohort
            if not mask.any():
                continue
            stats = {k: [] for k in ('ap_pooled', 'ap_new', 'dae_within45')}
            for run in seeds.values():
                p = np.load(run['path']/f'probs_{split}.npy', mmap_mode='r')
                stats['ap_pooled'].append(ap_pooled(p[mask], y[mask]))
                stats['ap_new'].append(ap_pooled(p[mask], new_y[mask]))
                stats['dae_within45'].append(dae_summary(run['angles'], defined & mask)['within45'])
            strata_json.append(
                dict(
                    tag='exploratory',
                    row=row,
                    stratum=name,
                    n=int(mask.sum()),
                    dae_n=int((defined & mask).sum()),
                    metrics={k: _stats(v) for k, v in stats.items()},
                )
            )
    comparisons, tiles = {}, {}
    for row in records:
        comparisons[row], tiles[row] = {}, {}
        refs = (('R5', CONTROLS.get(row)) if row in ARCH_ROWS or _quick_row(row)
                else ('R6', 'R7b', 'R7', 'R5', CONTROLS.get(row)))
        for ref in dict.fromkeys(refs):
            if ref is None:
                continue
            comp = _comparison(records, row, ref, units, B, seed)
            tile = _comparison(records, row, ref, np.arange(len(y)), B, seed)
            if comp is not None:
                comparisons[row][ref] = dict(
                    comp[0], tag='primary' if row == 'R7' and ref in ('R6', 'R7b') else 'exploratory'
                )
                tiles[row][ref] = dict(tile[0], tag='exploratory')
    secondaries, secondary_draws = {}, {}
    for name, mask, kind in (('S1', windy & masks['growing'], 'new_hist'),
                              ('S2', windy & secondary_defined, 'secondary_direction')):
        comp = _comparison(records, 'R7', 'R6', units, B, seed, mask, kind, pvalue=True)
        if comp is not None:
            secondaries[name], secondary_draws[name] = comp
            secondaries[name].update(tag='secondary', n_tiles=int(mask.sum()))
    if len(secondaries) == 2 and all('p' in c for c in secondaries.values()):
        order = sorted(secondaries, key=lambda k: secondaries[k]['p'])
        previous, reject = 0., True
        for rank, name in enumerate(order):
            c = secondaries[name]
            alpha = .05/(2-rank)
            previous = max(previous, min(1., (2-rank)*c['p']))
            reject = reject and c['p'] <= alpha
            c.update(_interval(c['delta'], secondary_draws[name], alpha=alpha))
            c.update(holm_p=previous, reject=bool(reject), ci_level=1-alpha)
    for entry in strata_json:
        entry['comparisons'] = {}
        mask = masks[entry['stratum']]
        for metric, kind in (('ap_pooled', 'hist'), ('ap_new', 'new_hist'), ('dae_within45', 'direction')):
            keep = mask & defined if kind == 'direction' else mask
            comp = _comparison(records, entry['row'], 'R6', units, B, seed, keep, kind)
            entry['comparisons'][metric] = None if comp is None else comp[0]
    label = 'val (selection set)' if split == 'val' else 'test (unsealed)'
    note = (
        f'{label}; mean ± sample std; 95% paired {unit} bootstrap B={B}, RNG={seed}. One group draw shared by both arms'
        ' and every paired seed; fixed paired seed mean. Frozen validation quantile bins; max histogram AP'
        f' error={max_error:.8f}. Exact sklearn AP metric columns and full-set paired deltas; histogram bootstrap CIs'
        f' and stratum deltas; tile CIs are appendix estimates. DAE shared defined intersection n={int(defined.sum())};'
        ' oracle k is observed annulus new-fire count. Growing means ≥5 observed new pixels; shrinking is its'
        ' complement, including stable/no-growth tiles. Exploratory architecture and quick-win rows: designed after'
        ' seed-0 results. Exploratory: uncorrected, hypothesis-generating. R3 ECE/Brier: balanced-sample'
        ' probabilities. Row tags apply to descriptive metric cells; contrast cells have their own tags. Only R7−R6'
        ' and R7−R7b AP contrasts are primary; S1/S2 secondary; other endpoints exploratory.'
    )
    table_rows = []
    ordered = list(MAIN_ROWS)+sorted(r for r in set(records)-set(MAIN_ROWS) if r not in ARCH_ROWS and not _quick_row(r))
    for row in ordered:
        if row not in records:
            table_rows.append([row, 'exploratory', 'pending', *['—']*(len(METRICS)+6)])
            continue
        seeds = records[row]
        values = [_mean_std([r['metrics'][k] for r in seeds.values()]) for k in METRICS]
        c = comparisons[row]
        per_seed = '; '.join(f"s{s}:{d:+.4f}" for s, d in (c.get('R6') or {}).get('per_seed', {}).items()) or '—'
        placebo_seed = '; '.join(f"s{s}:{d:+.4f}" for s, d in (c.get('R7b') or {}).get('per_seed', {}).items()) or '—'
        table_rows.append([row, rows_json[row]['tag'], str(len(seeds)), *values,
                           ('primary: ' if row == 'R7' else 'exploratory: ')+_ci(c.get('R6')),
                           ('primary: ' if row == 'R7' else 'exploratory: ')+_ci(c.get('R7b')),
                           ('primary: ' if row == 'R7' else 'exploratory: ')+per_seed,
                           ('primary: ' if row == 'R7' else 'exploratory: ')+placebo_seed,
                           'exploratory: '+_ci(tiles[row].get('R6')),
                           'exploratory: '+_mean_std([r['chance'] for r in seeds.values()])])
    headers = ['row', 'tag', 'seeds', *METRICS, 'Δ AP vs R6 [95% CI]', 'Δ AP vs R7b [95% CI]',
               'per-seed Δ vs R6', 'per-seed Δ vs R7b', 'tile Δ vs R6 (appendix)', 'DAE permutation chance']
    verdict = _verdict(comparisons, cluster is not None)
    _write_table(out, split, note+' Primary verdict: '+str(verdict['tier'] or verdict['status']), headers, table_rows)
    sr = [
        [
            e['row'],
            'exploratory',
            e['stratum'],
            e['n'],
            *[
                (
                    _mean_std([e['metrics'][m]['mean']])
                    if e['metrics'][m]['n'] == 1
                    else (
                        '—'
                        if e['metrics'][m]['mean'] is None
                        else f"{e['metrics'][m]['mean']:.4f} ± {e['metrics'][m]['std']:.4f}"
                    )
                )
                for m in ('ap_pooled', 'ap_new', 'dae_within45')
            ],
            *[_ci(e['comparisons'][m]) for m in ('ap_pooled', 'ap_new', 'dae_within45')],
        ]
        for e in strata_json
    ]
    _write_table(
        out,
        f'{split}_strata',
        note,
        [
            'row',
            'tag',
            'stratum',
            'n',
            'AP',
            'new AP',
            'DAE within45',
            'AP difference vs R6',
            'new AP difference vs R6',
            'DAE difference vs R6',
        ],
        sr,
    )
    ar = [[row, 'exploratory', _ci(comparisons[row].get('R7'))] for row in records if row.startswith('a')]
    _write_table(out, f'{split}_ablations', note, ['row', 'tag', 'AP difference vs R7 [95% CI]'], ar)
    sec_rows = [[k, 'secondary', _ci(c), c.get('p'), c.get('holm_p', 'pending'),
                 c.get('ci_level', .95), c.get('reject', 'pending')] for k, c in secondaries.items()]
    _write_table(
        out,
        f'{split}_secondaries',
        note + ' Holm over S1/S2 only; 97.5%/95% adjusted intervals.',
        ['endpoint', 'tag', 'R7 minus R6 [adjusted CI]', 'bootstrap p', 'Holm p', 'CI level', 'reject'],
        sec_rows,
    )
    blocks = {}
    extra_note = note+' designed after seed-0 results. Every cell in these blocks is exploratory. '
    extra_note += 'R12c: single-view + fusion head; R12 placebo control is R12p. '
    extra_note += 'Ensemble s0 is one averaged map; its R5 contrast pairs with R5 seed 0. '
    extra_note += (
        'Exploratory test rows require explicit TEST-NOMINATE: row ids (or rows=R12,R12p on TEST-UNSEAL:), at most two'
        ' including controls. '
    )
    if split == 'val':
        extra_note += 'Temperature rows use val_confirm evaluation_indices; deltas use the joint paired cohort.'
    for name, ids in (('architectures', [r for r in ARCH_ROWS if r in records]),
                      ('quickwins', sorted(r for r in records if _quick_row(r)))):
        blocks[name] = {}
        extra_rows = []
        for row in ids:
            seeds = records[row]
            # R5 minus shuffled R5 is the specified control direction
            a, b = ('R5', 'R5s') if row == 'R5s' else (row, CONTROLS.get(row))
            control = comparisons.get(a, {}).get(b)
            blocks[name][row] = dict(tag='exploratory', row=row,
                                    vs_R5=comparisons[row].get('R5'),
                                    control_contrast=f'{a}−{b}' if b else None, control=control)
            values = [_mean_std([r['metrics'][k] for r in seeds.values()]) for k in METRICS]
            cells = [str(len(seeds)), rows_json[row]['metric_split'], *values,
                     _ci(comparisons[row].get('R5')), f'{a}−{b}' if b else '—', _ci(control)]
            extra_rows.append([row, 'exploratory', *['exploratory: '+v for v in cells]])
        _write_table(out, f'{split}_{name}', extra_note,
                     ['row', 'tag', 'seeds', 'metric split', *METRICS, 'Δ AP vs R5 [95% CI]',
                      'control contrast', 'control Δ AP [95% CI]'], extra_rows)
    payload = dict(
        split=split,
        label=label,
        note=note,
        bootstrap=dict(B=B, seed=seed, unit=unit),
        tags=dict(primary=['R7-R6 AP', 'R7-R7b AP'], secondary=['S1', 'S2'], default='exploratory'),
        max_hist_ap_error=max_error,
        dae_n=int(defined.sum()),
        secondary_dae=dict(
            rows=['R6', 'R7'], seeds=secondary_seeds, tile_indices=np.flatnonzero(windy & secondary_defined).tolist()
        ),
        no_prev_excluded=int((~np.any(prev == 1, axis=(1, 2))).sum()),
        strata_cuts=cuts,
        architectures=blocks['architectures'],
        quickwins=blocks['quickwins'],
        rows=rows_json,
        comparisons=comparisons,
        tile_comparisons=tiles,
        verdict=verdict,
        secondaries=secondaries,
        stratification=strata_json,
        ablations={r: comparisons[r].get('R7') for r in records if r.startswith('a')},
    )
    (out/f'{split}.json').write_text(json.dumps(_clean(payload), indent=2, allow_nan=False)+'\n')
    print(f'{out}/{split}.md\n{out}/{split}.tex\n{out}/{split}.json\n'
          f'{len(records)} completed rows; {unit}; max histogram AP error={max_error:.8f}; '
          f'primary={verdict["tier"] or "pending"}')
    return out/f'{split}.md', out/f'{split}.tex'


def main():
    parser = argparse.ArgumentParser(description='Selection-set tables; test requires a TEST-UNSEAL: decision line.')
    parser.add_argument('--root')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--runs-dir')
    parser.add_argument('--data-dir', help='data directory; test unseal follows the resolved NPZ location')
    parser.add_argument('--out-dir')
    parser.add_argument('--groups')
    parser.add_argument('--bootstrap', dest='B', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--bins', dest='nbins', type=int, default=1024)
    parser.add_argument('--permutations', dest='n_perm', type=int, default=200)
    make_tables(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
