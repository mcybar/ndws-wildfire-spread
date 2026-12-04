"""Conn 2x2: models trained on original or spotting-filtered labels, scored on original or filtered val labels.

Reads the four cells (oo = Table 3, cc / co / oc from reports/p6/conn) and adds seed-paired fire-cluster
contrasts on val_confirm, variant centre. AP is only compared inside one label set (different positives).
usage: python -m scripts.p6_conn [--out reports/p6/conn] [--B 2000]   writes compare.json, compare.md
"""
from src.provenance import command
import argparse, json, sys
from pathlib import Path
import numpy as np
from src import p6 as P6
from src import spread as S
from src.utils import git_sha
from scripts.spread_eval import KEYS, VARIANTS

ROWS = ['R3', 'R4', 'R5', 'R5s', 'R6', 'R7', 'R7b', 'R11']
CELLS = {'oo': 'reports/spread/val_rows.json', 'cc': 'reports/p6/conn/cc/val_rows.json',
         'co': 'reports/p6/conn/co/val_rows.json', 'oc': 'reports/p6/conn/oc/val_rows.json'}
MODEL_PAIRS = ['R5', 'R6', 'R7', 'R7b', 'R11', 'R5s']
CONN_PAIRS = ['R6-R5', 'R7-R6', 'R7-R7b', 'R5s-R5', 'R11-R5']
RULE = 'no effect when the 95% CI contains 0 or |delta| < 0.008; otherwise helps (delta > 0) or hurts (delta < 0)'


def seeds(runs, row):
    return sorted(p.parent.name for p in Path(runs, row).glob('s*/probs_val.npy'))


def load(runs, row, ss, C):
    return [np.load(Path(runs, row, s, 'probs_val.npy')).astype(np.float32)[C] for s in ss]


def reading(c):
    if c['lo'] <= 0 <= c['hi'] or abs(c['delta']) < 0.008:
        return 'no effect'
    return 'helps' if c['delta'] > 0 else 'hurts'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='reports/p6/conn')
    ap.add_argument('--B', type=int, default=2000)
    args = ap.parse_args()
    cells = {c: json.loads(Path(p).read_text()) for c, p in CELLS.items()}
    C = np.asarray(json.loads(Path('data/splits/val_halves.json').read_text())['val_confirm'])
    groups = np.asarray(json.loads(Path('data/splits/groups_val.json').read_text()))[C]

    # label diff: the filter may only turn positives into unknown
    with np.load('data/ndws_val.npz') as f:
        x, yo = f['x'], f['y']
    with np.load('conn/data/ndws_val.npz') as f:
        assert np.array_equal(f['x'], x)
        yc = f['y']
    ch = yo != yc
    only = bool(((yo[ch] == 1) & (yc[ch] == -1)).all())
    assert only, 'conn labels differ from the original other than 1 -> -1'
    prev = x[:,11]; geo = S.geometry(prev)
    t = {
        'orig': S.target(yo, prev, geo, **VARIANTS['centre'])[C],
        'conn': S.target(yc, prev, geo, **VARIANTS['centre'])[C],
    }
    band = {
        k: dict(
            n_cand=int((v != -1).sum()), n_pos=int((v == 1).sum()), base_rate=float((v == 1).sum() / (v != -1).sum())
        )
        for k, v in t.items()
    }
    labels = dict(n_tiles=int(ch.any((1, 2)).sum()), n_pos_orig=int((yo == 1).sum()), n_pos_conn=int((yc == 1).sum()),
                  n_changed=int(ch.sum()), only_pos_to_unknown=only, band=band)

    # 2x2 table: single rows = seed mean of each cell's seeds, ens rows = the ensemble entry
    rows, effects = {}, {}
    for row in ROWS:
        keys = [row] + [f'{row} ens'] * ('ens' in cells['cc'][row])
        for key in keys:
            rows[key], effects[key] = {}, {}
            for v in VARIANTS:
                m = {}
                for k in KEYS + ['base_rate']:
                    m[k] = {}
                    for c in ('oo', 'oc', 'co', 'cc'):
                        ss = ['ens'] if key.endswith(' ens') else [s for s in cells[c][row] if s != 'ens']
                        m[k][c] = float(np.mean([cells[c][row][s][v]['confirm'][k] for s in ss]))
                rows[key][v] = m
                a = m['band_ap']
                effects[key][v] = dict(model_on_orig=a['co']-a['oo'], model_on_conn=a['cc']-a['oc'],
                                       label_on_orig_model=a['oc']-a['oo'], label_on_conn_model=a['cc']-a['co'])

    # paired contrasts: same seeds, same target, fire-cluster bootstrap on val_confirm
    def contrast(ra, a, rb, b, lab):
        ss = sorted(set(seeds(ra, a)) & set(seeds(rb, b)))
        r = P6.boot_delta(load(ra, a, ss, C), load(rb, b, ss, C), t[lab], groups, B=args.B)
        r.update(seeds=ss, n_pos=int(sum(d > 0 for d in r['per_seed'])))
        return r
    cons = {}
    for lab in ('orig', 'conn'):
        for r in MODEL_PAIRS:
            cons[f'{lab}:centre:conn/{r}-orig/{r}'] = contrast('conn/runs', r, 'runs', r, lab)
    for pair in CONN_PAIRS:
        a, b = pair.split('-')
        cons[f'conn:centre:{pair}'] = contrast('conn/runs', a, 'conn/runs', b, 'conn')
    read = dict(rule=RULE, R5_model_on_orig=reading(cons['orig:centre:conn/R5-orig/R5']),
                R5_model_on_conn=reading(cons['conn:centre:conn/R5-orig/R5']))

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        git_sha=git_sha(), cmd=command(), cells=CELLS, headline=dict(variant='centre', split='confirm'), B=args.B
    )
    doc = dict(meta=meta, labels=labels, rows=rows, effects=effects, contrasts=cons, reading=read)
    (out/'compare.json').write_text(json.dumps(doc, indent=1))

    L = [
        '# Conn 2x2 (val_confirm, variant centre, band AP)',
        '',
        (
            f"Val labels: {labels['n_changed']:,} of {labels['n_pos_orig']:,} positives set to -1 (spotting),"
            f" {labels['n_tiles']} tiles touched."
        ),
        (
            f"Band base rate: orig {band['orig']['base_rate']:.4f} ({band['orig']['n_pos']}/{band['orig']['n_cand']}),"
            f" conn {band['conn']['base_rate']:.4f} ({band['conn']['n_pos']}/{band['conn']['n_cand']}). Compare AP only"
            " within one label set."
        ),
        '',
        (
            '| row | oo | co | oc | cc | model on orig (co-oo) | model on conn (cc-oc) | label, orig model (oc-oo) |'
            ' label, conn model (cc-co) |'
        ),
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for key in rows:
        a, e = rows[key]['centre']['band_ap'], effects[key]['centre']
        L.append(
            f"| {key} | {a['oo']:.4f} | {a['co']:.4f} | {a['oc']:.4f} | {a['cc']:.4f} | {e['model_on_orig']:+.4f} | "
            f"{e['model_on_conn']:+.4f} | {e['label_on_orig_model']:+.4f} | {e['label_on_conn_model']:+.4f} |"
        )
    L += ['', '| contrast | delta | 95% CI | p | seeds > 0 | reading |', '|---|---|---|---|---|---|']
    for k, c in cons.items():
        L.append(
            f"| {k} | {c['delta']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | {c['p']:.3f} |"
            f" {c['n_pos']}/{len(c['seeds'])} | {reading(c)} |"
        )
    L += [
        '',
        f"Rule: {RULE}.",
        f"R5 model effect: on original labels {read['R5_model_on_orig']}, on conn labels {read['R5_model_on_conn']}.",
    ]
    (out/'compare.md').write_text('\n'.join(L)+'\n')
    print('R5 model effect', read['R5_model_on_orig'], read['R5_model_on_conn'])


if __name__ == '__main__':
    main()
