"""final scorer (D-029): frames F64, W48, ALLPIX on val, or on test behind the TEST-UNSEAL gate.
row list P6-TEST-ROWS-v2; thresholds always from val_search; ensembles from src.p6"""

from src.provenance import command, require_unseal
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from src import p6 as P6
from src import spread as S
from src.metrics import ap_pooled
from src.utils import git_sha

VAR = {
    'centre': dict(km=5, mask_centre=True),
    'main': dict(km=5),
    'km3': dict(km=3),
    'connected': dict(rule='connected'),
    'km3_centre': dict(km=3, mask_centre=True),
    'connected_centre': dict(rule='connected', mask_centre=True),
}
RULES = {'B_downwind': False, 'B_downwind_upslope': True}
PUBLISHED = {'huot_nn': 0.284, 'huot_persistence': 0.115, 'huot_logreg': 0.198, 'esparza_convae_64': 0.327}
CODE = ['src/p6.py', 'src/spread.py', 'src/metrics.py', 'scripts/p6_final.py']
S15, S04 = [f's{k}' for k in range(1, 6)], [f's{k}' for k in range(5)]


def tags(name):
    return S15 if name in P6.TOPK else S04


def layout(split):
    rules = ['B_dist', 'B_downwind', 'B_downwind_upslope']
    f64 = {r: list(VAR) for r in ['bandhv_ens', 'R5_ens', 'R6_ens', 'R7_ens', 'R7b_ens'] + rules}
    f64.update({f'{m}_{s}': ['centre'] for m in ('bandhv', 'R5', 'R6', 'R7', 'R7b') for s in tags(m)})
    w48 = ['bandhv_ens', 'cr25_A_ens', 'R5_ens'] + rules + [f'{m}_{s}' for m in ('bandhv', 'cr25_A') for s in S15]
    allpix = {
        r: ['full64', 'full64_nocentre', 'crop32']
        for r in ['R1_s0', 'R3_s0', 'R4_s0', 'R5_ens'] + [f'R5_{s}' for s in S04]
    }
    allpix.update({f'{m}_{s}': ['full64'] for m in ('R6', 'R7', 'R7b') for s in S04 + ['ens']})
    con = {
        'F64': [
            ('centre', 'bandhv_ens', 'R5_ens'),
            ('centre', 'bandhv_ens', 'B_downwind_upslope'),
            ('centre', 'R5_ens', 'B_downwind_upslope'),
            ('centre', 'R6', 'R5'),
            ('centre', 'R7', 'R6'),
            ('centre', 'R7', 'R7b'),
        ],
        'W48': [('centre', 'bandhv_ens', 'cr25_A_ens'), ('centre', 'cr25_A_ens', 'R5_ens')],
        'ALLPIX': [('full64', 'R6', 'R5'), ('full64', 'R7', 'R6'), ('full64', 'R7', 'R7b')],
    }
    if split == 'val':  # val-only pre-retrain rows (D-033), never on test
        f64['bandhv_pre_ens'] = list(VAR)
        f64.update({f'bandhv_pre_{s}': ['centre'] for s in S15})
        w48 += ['bandhv_pre_ens', 'cr25_A_pre_ens'] + [f'{m}_pre_{s}' for m in ('bandhv', 'cr25_A') for s in S15]
        con['F64'].append(('centre', 'bandhv_ens', 'bandhv_pre_ens'))
        con['W48'].append(('centre', 'cr25_A_ens', 'cr25_A_pre_ens'))
    return dict(F64=f64, W48={r: ['centre'] for r in w48}, ALLPIX=allpix), con


def paths(name, tag, split):
    if tag == 'ens':
        return [f'{d}/probs_{split}.npy' for d in P6.FINAL[name]]
    d = P6.FINAL[name][tags(name).index(tag)] if name in P6.FINAL else f'runs/{name}/{tag}'
    return [f'{d}/probs_{split}.npy']


def needed(rows, cons, split):
    names = {r.rsplit('_', 1)[0] for f in rows for r in rows[f] if not r.startswith('B_')}
    names |= {m for f in cons for _, a, b in cons[f] for m in (a, b) if '_' not in m}
    return sorted({p for n in names for t in (['ens'] if n in P6.FINAL else ['s0']) for p in paths(n, t, split)})


def keras_pr_auc(p, y, n=200):
    """Keras interpolated PR-AUC, matching tf.keras.metrics.AUC(curve='PR').

    Reimplements Keras's AUC.interpolate_pr_auc (Apache-2.0), with the
    default 200 thresholds used by Huot et al.; this is not sklearn AP.
    https://github.com/keras-team/keras/blob/v3.12.0/keras/src/metrics/confusion_metrics.py
    """
    keep = np.asarray(y) != -1
    s, lab = np.asarray(p)[keep].astype(np.float64), np.asarray(y)[keep] == 1
    thr = np.concatenate([[-1e-7], np.arange(1, n - 1) / (n - 1), [1 + 1e-7]])
    sp, sa = np.sort(s[lab]), np.sort(s)
    tp = (len(sp) - np.searchsorted(sp, thr, 'right')).astype(np.float64)  # p > thr
    pp = (len(sa) - np.searchsorted(sa, thr, 'right')).astype(np.float64)
    fn = len(sp) - tp
    dtp, dp = tp[:-1] - tp[1:], pp[:-1] - pp[1:]
    slope = np.divide(dtp, dp, out=np.zeros_like(dtp), where=dp > 0)
    icpt = tp[1:] - slope * pp[1:]
    ratio = np.divide(pp[:-1], pp[1:], out=np.ones_like(dtp), where=(pp[:-1] > 0) & (pp[1:] > 0))
    den = tp[1:] + fn[1:]
    return float(np.sum(np.divide(slope * (dtp + icpt * np.log(ratio)), den, out=np.zeros_like(dtp), where=den > 0)))


class Split:
    """one split's arrays, frames and maps under --root"""

    def __init__(s, root, split, x, y, groups):
        s.root, s.split, s.x, s.y, s.n, s.groups = root, split, x, y, len(x), groups
        s.fr, s.tg = {}, {}

    def frame(s, f):
        if f not in s.fr:
            x, y = s.x, s.y
            if f == 'W48':
                off = P6.windows(s.n)
                x, y = P6.cut(x, off), P6.window_labels(y, off)
            s.fr[f] = dict(x=x, y=y, prev=x[:, 11], geo=S.geometry(x[:, 11]))
        return s.fr[f]

    def kw(s, f, v):
        return dict(km=5) if f == 'W48' else VAR[v]

    def target(s, f, v):
        if (f, v) not in s.tg:
            d = s.frame(f)
            s.tg[f, v] = S.target(d['y'], d['prev'], d['geo'], **s.kw(f, v))
        return s.tg[f, v]

    def member_maps(s, name, f):
        return [s.fit(m, f) for m in P6.members(name, s.split, root=s.root)]

    def fit(s, p, f):
        return P6.cut(p, P6.windows(s.n)) if f == 'W48' and p.shape[-1] == 64 else p

    def map(s, row, f, rules=None):
        if row == 'B_dist':
            g = s.frame(f)['geo']
            return (1 / (1 + np.where(np.isfinite(g['dist']), g['dist'], 99))).astype(np.float32)
        if row in RULES:
            d = s.frame(f)
            return S.predict_rule(rules[row], d['x'], d['geo'], RULES[row])
        name, tag = row.rsplit('_', 1)
        if tag == 'ens':
            return s.fit(P6.ens(name, s.split, root=s.root), f)
        return s.fit(np.load(s.root / paths(name, tag, s.split)[0]).astype(np.float32), f)


def load(root, split, labels=True):
    z = np.load(root / f'data/ndws_{split}.npz')
    x, y = z['x'], (z['y'] if labels else None)
    return Split(root, split, x, y, np.asarray(json.load(open(root / f'data/splits/groups_{split}.json'))))


def band_frame(f, rows, cons, ev, val, subsets, rules, B):
    """F64 or W48: metrics per row x variant x subset, thr from val_search of the same row/frame/variant"""
    search = np.asarray(json.load(open(val.root / 'data/splits/val_halves.json'))['val_search'])
    out, thrs = {}, {}
    d = ev.frame(f)
    for row, variants in rows.items():
        p, pv = ev.map(row, f, rules), (val.map(row, f, rules) if val is not ev else None)
        pv = p if pv is None else pv
        boot = row.endswith('_ens') or row.startswith('B_')
        out[row] = {}
        for v in variants:
            tv = val.target(f, v)
            thr = S.f1_threshold(pv[search], tv[search])
            t, kw = ev.target(f, v), ev.kw(f, v)
            out[row][v] = {}
            for sub, idx in subsets.items():
                m = S.evaluate(
                    p[idx], d['y'][idx], d['prev'][idx], {k: a[idx] for k, a in d['geo'].items()}, thr=thr, **kw
                )
                m.update(n_cand=int((t[idx] != -1).sum()), n_pos=int((t[idx] == 1).sum()))
                if boot:
                    b = P6.boot_ap(p[idx], t[idx], ev.groups[idx], B)
                    m.update(ap_lo=b['lo'], ap_hi=b['hi'])
                out[row][v][sub] = m
    c = {}
    for v, a, b in cons:
        t = ev.target(f, v)
        if a.endswith('_ens') or b.startswith('B_'):
            pa, pb, seeds = [ev.map(a, f, rules)], [ev.map(b, f, rules)], ['ens']
        else:
            pa, pb, seeds = ev.member_maps(a, f), ev.member_maps(b, f), tags(a)
        c[f'{f}:{v}:{a}-{b}'] = contrast(pa, pb, t, ev.groups, subsets, seeds, B)
    return out, c


def contrast(pa, pb, t, groups, subsets, seeds, B):
    out = {}
    for sub, idx in subsets.items():
        r = P6.boot_delta([p[idx] for p in pa], [p[idx] for p in pb], t[idx], groups[idx], B)
        out[sub] = dict(
            delta=r['delta'],
            lo=r['lo'],
            hi=r['hi'],
            p=r['p'],
            per_seed=r['per_seed'],
            n_pos=int(sum(x > 0 for x in r['per_seed'])),
            seeds=seeds,
        )
    return out


def allpix_cell(p, y):
    return dict(
        ap=ap_pooled(p, y),
        keras_pr_auc=keras_pr_auc(p, y),
        n_pos=int((y == 1).sum()),
        base_rate=float((y == 1).sum() / (y != -1).sum()),
    )


def allpix_frame(rows, cons, ev, subsets, B):
    y = ev.y
    yc = y.copy()
    yc[:, 32, 31] = -1
    offs = [np.random.default_rng(100 + k).integers(0, 33, (ev.n, 2)) for k in range(5)]
    yk = [P6.cut(y, o, 32) for o in offs]
    out = {}
    for row, crops in rows.items():
        p = ev.map(row, 'F64')
        out[row] = {}
        for crop in crops:
            out[row][crop] = {}
            for sub, idx in subsets.items():
                if crop == 'full64':
                    out[row][crop][sub] = allpix_cell(p[idx], y[idx])
                elif crop == 'full64_nocentre':
                    out[row][crop][sub] = allpix_cell(p[idx], yc[idx])
                else:
                    per = [allpix_cell(P6.cut(p, o, 32)[idx], yy[idx]) for o, yy in zip(offs, yk)]
                    m = {k: float(np.mean([q[k] for q in per])) for k in ('ap', 'keras_pr_auc', 'base_rate')}
                    m.update(
                        ap_sd=float(np.std([q['ap'] for q in per])),
                        keras_pr_auc_sd=float(np.std([q['keras_pr_auc'] for q in per])),
                        n_pos=int(sum(q['n_pos'] for q in per)),
                        per_crop=[dict(ap=q['ap'], keras_pr_auc=q['keras_pr_auc']) for q in per],
                    )
                    out[row][crop][sub] = m
    c = {
        f'ALLPIX:{v}:{a}-{b}': contrast(
            ev.member_maps(a, 'F64'), ev.member_maps(b, 'F64'), y, ev.groups, subsets, tags(a), B
        )
        for v, a, b in cons
    }
    return out, c


def md(doc, sub):
    L = [
        f"# P6 final scorer, split {doc['meta']['split']} ({sub})",
        '',
        '| frame | row | band AP [95% CI] | F1 | rec@20% | dir<=45 |',
        '|---|---|---|---|---|---|',
    ]
    for f in ('F64', 'W48'):
        for row, vs in doc['frames'].get(f, {}).items():
            m = vs['centre'][sub]
            ci = f" [{m['ap_lo']:.4f}, {m['ap_hi']:.4f}]" if 'ap_lo' in m else ''
            L.append(
                f"| {f} | {row} | {m['band_ap']:.4f}{ci} | {m['f1']:.3f} | {m['recall_top20']:.3f} |"
                f" {m['dir_within45']:.3f} |"
            )
    if 'ALLPIX' in doc['frames']:
        L += ['', '| ALLPIX row | crop | AP | Keras PR-AUC |', '|---|---|---|---|']
        L += [
            f"| {row} | {c} | {m[sub]['ap']:.4f} | {m[sub]['keras_pr_auc']:.4f} |"
            for row, cs in doc['frames']['ALLPIX'].items()
            for c, m in cs.items()
        ]
    L += ['', '| contrast | delta [95% CI] | p |', '|---|---|---|']
    L += [
        f"| {k} | {c[sub]['delta']:+.4f} [{c[sub]['lo']:+.4f}, {c[sub]['hi']:+.4f}] | {c[sub]['p']:.3f} |"
        for k, c in doc['contrasts'].items()
    ]
    return '\n'.join(L) + '\n'


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--split', required=True, choices=['val', 'test'])
    a.add_argument('--root', default='.')
    a.add_argument('--out', default=None)
    a.add_argument('--B', type=int, default=2000)
    a.add_argument('--frames', default='F64,W48,ALLPIX')
    a = a.parse_args()
    root = Path(a.root).resolve()
    frames = a.frames.split(',')
    rows, cons = layout(a.split)
    rows, cons = {f: rows[f] for f in frames}, {f: cons[f] for f in frames}
    meta = dict(split=a.split)
    if a.split == 'test':
        # Authorize before opening labels; the manifest below protects the nominated maps.
        require_unseal('test', root)
        meta['unseal_line'] = [
            l for l in (root / 'docs/DECISIONS.md').read_text().splitlines() if l.startswith('TEST-UNSEAL:')
        ][-1]
        man = json.load(open(root / 'reports/p6/final/infer_manifest.json'))
        tail = lambda q: '/'.join(str(q).split('/')[-3:])
        want = {tail(m['probs_test']['path']): m['probs_test']['sha256'] for m in man['models'].values()}
        want.update({tail(k): h for k, h in man['existing'].items()})
        inputs = {}
        for q in needed(rows, cons, 'test'):
            inputs[q] = P6.sha256(root / q)
            if want.get(tail(q)) != inputs[q]:
                raise SystemExit(f'manifest sha256 mismatch: {q}')
    else:
        inputs = {q: P6.sha256(root / q) for q in needed(rows, cons, 'val')}
    ev = load(root, a.split)
    val = ev if a.split == 'val' else load(root, 'val')
    halves = json.load(open(root / 'data/splits/val_halves.json'))
    subsets = (
        {'confirm': np.asarray(halves['val_confirm']), 'full': np.arange(ev.n)}
        if a.split == 'val'
        else {'test': np.arange(ev.n)}
    )
    rules = None
    if 'F64' in frames or 'W48' in frames:
        z = np.load(root / 'data/ndws_train.npz')
        xt, yt = z['x'], z['y']
        gt = S.geometry(xt[:, 11])
        rules = {r: S.fit_rule(xt, yt, gt, terr) for r, terr in RULES.items()}
        del xt, yt, gt
    out_f, out_c = {}, {}
    for f in frames:
        if f == 'ALLPIX':
            r, c = allpix_frame(rows[f], cons[f], ev, subsets, a.B)
        else:
            r, c = band_frame(f, rows[f], cons[f], ev, val, subsets, rules, a.B)
        out_f[f] = r
        out_c.update(c)
    code = {f: subprocess.check_output(['git', 'hash-object', f], cwd=P6.ROOT, text=True).strip() for f in CODE}
    meta.update(
        git_sha=git_sha(),
        cmd=command(),
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        B=a.B,
        seed=0,
        n_tiles=ev.n,
        list='P6-TEST-ROWS-v2',
        thr_from='val_search',
        code=code,
        inputs=inputs,
        published=PUBLISHED,
    )
    doc = dict(meta=meta, frames=out_f, contrasts=out_c)
    out = Path(a.out) if a.out else root / 'reports/p6/final'
    out.mkdir(parents=True, exist_ok=True)
    # atomic: nothing derived from labels leaves the process before the json is on disk
    tmp = out / f'{a.split}.json.tmp'
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.rename(out / f'{a.split}.json')
    sub = next(iter(subsets))
    (out / f'{a.split}.md').write_text(md(doc, sub))
    head = out_f.get('F64', {}).get('bandhv_ens', {}).get('centre', {}).get(sub, {}).get('band_ap')
    print(
        f'wrote {out}/{a.split}.json: {len(frames)} frames, {sum(len(r) for r in out_f.values())} rows, {len(out_c)}'
        ' contrasts'
        + (f', bandhv_ens F64 centre {sub} band AP {head:.4f}' if head is not None else '')
    )


if __name__ == '__main__':
    main()
