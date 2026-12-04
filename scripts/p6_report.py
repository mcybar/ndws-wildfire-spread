"""numbers of the final report. every number printed in project/final/main.tex is \\num{key};
this file holds the entry list and writes gen/numbers.tex + gen/numbers.json.
usage: python -m scripts.p6_report [--reports reports/p6] [--out gen/]"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_META = 'reports/run_meta.json'
TEXT_NUMBERS = 'reports/text_numbers.json'


def artifact(source):
    """Read committed report inputs; run paths are keys in the metadata snapshot."""
    snapshot = json.loads((ROOT/RUN_META).read_text())['sources']
    return snapshot[source] if source in snapshot else json.loads((ROOT/source).read_text())

ROWS, CON, A3, A6 = (
    'reports/spread/val_rows.json',
    'reports/spread/contrasts.json',
    'reports/audit/A3_leakage.json',
    'reports/audit/A6_stats.json',
)
CB, CTX, SPOT, WIND, FT = (
    'analysis/centre_bias_check.json',
    'analysis/context_probe.json',
    'conn/data/filter_stats.json',
    'reports/audit/A1_A4_wind.json',
    'analysis/ft_read.json',
)

# json entries: key, source, pointer, fmt
J = [
    ('n.all', A3, 'n_tiles', 'int,'),
    ('n.train', A6, 'train/n_tiles', 'int,'),
    ('n.val', A6, 'val/n_tiles', 'int,'),
    ('n.test', 'reports/p6/final/test.json', 'meta/n_tiles', 'int,'),
    ('n.search', A3, 'val_search_n', 'd'),
    ('n.confirm', A3, 'val_confirm_n', 'd'),
    ('n.valgroups', A3, 'splits/val/n_groups', 'd'),
    ('n.grow', ROWS, 'R5/ens/centre/confirm/n_tiles', 'd'),
    ('base.rate', ROWS, 'R5/ens/centre/confirm/base_rate', '.3f'),
    ('sector.chance', ROWS, 'R5/ens/centre/confirm/top1_chance', '.3f'),
    ('rr.low', CB, 'val/d in [1]/0/ratio', '.1f'),
    ('rr.mid', CB, 'val/d in [1]/1/ratio', '.2f'),
    ('rr.high', CB, 'val/d in [1]/2/ratio', '.1f'),
    ('ctx.crop', CTX, 'A_crop_trained/mean_gain_full_minus_window', 'signed3'),
    ('spot.train', SPOT, 'train/frac', 'pct0'),
    ('spot.val', SPOT, 'val/frac', 'pct0'),
    ('flip.down', WIND, 'A1/strata/all/to/downwind_fraction', '.3f'),
    ('flip.null', WIND, 'A1/strata/all/to/permutation_mean', '.3f'),
    ('flip.windy', WIND, 'A1/strata/high_new20/to/downwind_fraction', '.3f'),
    ('c.r7r6.d', CON, 'confirm:centre:R7-R6/delta', 'signed3'),
    ('c.r7r6.lo', CON, 'confirm:centre:R7-R6/lo', 'signed3'),
    ('c.r7r6.hi', CON, 'confirm:centre:R7-R6/hi', 'signed3'),
    ('c.r7r7b.d', CON, 'confirm:centre:R7-R7b/delta', 'signed3'),
    ('c.r7r7b.lo', CON, 'confirm:centre:R7-R7b/lo', 'signed3'),
    ('c.r7r7b.hi', CON, 'confirm:centre:R7-R7b/hi', 'signed3'),
    ('c.r6r5.d', CON, 'confirm:centre:R6-R5/delta', 'signed3'),
    ('c.r6r5.lo', CON, 'confirm:centre:R6-R5/lo', 'signed3'),
    ('c.r6r5.hi', CON, 'confirm:centre:R6-R5/hi', 'signed3'),
    ('c.r11r5.d', CON, 'confirm:centre:R11-R5/delta', 'signed3'),
    ('c.r11r5.lo', CON, 'confirm:centre:R11-R5/lo', 'signed3'),
    ('c.r11r5.hi', CON, 'confirm:centre:R11-R5/hi', 'signed3'),
    ('c.r5sr5.d', CON, 'confirm:centre:R5s-R5/delta', 'signed3'),
    ('c.r5sr5.lo', CON, 'confirm:centre:R5s-R5/lo', 'signed3'),
    ('c.r5sr5.hi', CON, 'confirm:centre:R5s-R5/hi', 'signed3'),
    ('ft.d', FT, 'rule/mean_delta', 'signed3'),
    ('cfg.lr', 'runs/R5/s0/metrics.json', 'config/lr', 'g'),
    ('cfg.wd', 'runs/R5/s0/metrics.json', 'config/weight_decay', 'g'),
    ('cfg.bs', 'runs/R5/s0/metrics.json', 'config/batch_size', 'd'),
]


def p6(rep):
    """E-4 entries from the P6 artifacts under rep (val only; test comes with E-5)"""
    V, CO, ST, CA, AB, SA = (
        f'{rep}/{f}'
        for f in (
            'final/val.json',
            'conn/compare.json',
            'strata/strata.json',
            'calib/calibration.json',
            'ablation/ablation.json',
            'saliency/saliency.json',
        )
    )
    out = []
    short = {'R5_ens': 'r5', 'B_downwind_upslope': 'b3', 'B_dist': 'b1', 'cr25_A_ens': 'cr'}
    for frame, rows, ms in (
        (
            'F64',
            ('R5_ens', 'B_downwind_upslope', 'B_dist'),
            ('band_ap', 'ap_lo', 'ap_hi', 'f1', 'recall_top20', 'prec_at_r80', 'dir_within45', 'top1'),
        ),
        (
            'W48',
            ('cr25_A_ens', 'R5_ens', 'B_downwind_upslope'),
            ('band_ap', 'ap_lo', 'ap_hi', 'f1', 'recall_top20', 'dir_within45', 'top1'),
        ),
    ):
        out += [
            (f'{frame}.{short[r]}.{m}', V, f'frames/{frame}/{r}/centre/confirm/{m}', '.3f') for r in rows for m in ms
        ]
    out += [('F64.dir_n', V, 'frames/F64/R5_ens/centre/confirm/dir_n', 'd'),
            ('F64.npos', V, 'frames/F64/R5_ens/centre/confirm/n_pos', 'int,'),
            ('F64.base', V, 'frames/F64/R5_ens/centre/confirm/base_rate', '.3f')]
    out += [(f'var.{v}.{short[r]}', V, f'frames/F64/{r}/{v}/confirm/band_ap', '.3f')
            for v in ('main', 'km3', 'connected', 'km3_centre') for r in ('R5_ens', 'B_downwind_upslope')]
    for c, k in (('F64:centre:R5_ens-B_downwind_upslope', 'r5b3'), ('W48:centre:cr25_A_ens-R5_ens', 'crr5')):
        out += [(f'c.{k}.{m}', V, f'contrasts/{c}/confirm/{m}', 'signed3') for m in ('delta', 'lo', 'hi')]
    out += [
        ('conn.px', CO, 'labels/n_pos_orig', 'int,'),
        ('conn.spot', CO, 'labels/n_changed', 'int,'),
        ('conn.band.orig', CO, 'labels/band/orig/n_pos', 'int,'),
        ('conn.band.conn', CO, 'labels/band/conn/n_pos', 'int,'),
    ]
    for lab in ('orig', 'conn'):
        out += [
            (f'conn.{lab}.{m}', CO, f'contrasts/{lab}:centre:conn/R5-orig/R5/{m}', 'signed3')
            for m in ('delta', 'lo', 'hi')
        ]
    for k, c in (('s.wind1', 'wind:1:R5s-R5'),):
        out += [(f'{k}.{m}', ST, f'contrasts/{c}/{m}', 'signed3') for m in ('delta', 'lo', 'hi')]
    out += [
        ('s.erc0.base', ST, 'rows/R5/erc/0/base_rate', '.3f'),
        ('s.erc2.base', ST, 'rows/R5/erc/2/base_rate', '.3f'),
    ]
    for m in ('R5', 'cr25_A'):
        out += [(f'cal.{m}.T', CA, f'rows/{m}/T', '.3f')]
        out += [(f'cal.{m}.ece.{w}', CA, f'rows/{m}/confirm/{w}/ece15', '.4f') for w in ('before', 'after')]
    out += [('ab.ref', AB, 'rows/R5/ref/band_ap', '.3f')]
    out += [(f'ab.{m}.{g}', AB, f'rows/{m}/groups/{g}/delta_mean', 'signed3') for m in ('R5', 'cr25_A')
            for g in ('fire', 'covariates', 'wind', 'drought', 'weather', 'terrain', 'vegetation', 'population')]
    out += [(f'ab.{m}.wind.sd', AB, f'rows/{m}/groups/wind/delta_sd', '.3f') for m in ('R5', 'cr25_A')]
    out += [(f'sal.{g}', SA, f'rows/R5/group_share/{g}', '.3f')
            for g in ('fire', 'terrain', 'vegetation', 'drought', 'weather', 'wind', 'population')]
    return out


def p6_test(rep):
    """E-5 entries: test numbers from final/test.json, each next to its dev twin from final/val.json"""
    V, TE, TR = f'{rep}/final/val.json', f'{rep}/final/test.json', f'{rep}/final/train.json'
    out = []
    short = {'R5_ens': 'r5', 'B_downwind_upslope': 'b3', 'cr25_A_ens': 'cr'}
    for frame, rows in (
        ('F64', ('R5_ens', 'B_downwind_upslope')),
        ('W48', ('cr25_A_ens', 'R5_ens', 'B_downwind_upslope')),
    ):
        out += [(f't.{frame}.{short[r]}.{m}', TE, f'frames/{frame}/{r}/centre/test/{m}', '.3f')
                for r in rows for m in ('band_ap', 'ap_lo', 'ap_hi', 'f1', 'recall_top20', 'dir_within45', 'top1')]
    out += [
        ('t.F64.base', TE, 'frames/F64/R5_ens/centre/test/base_rate', '.3f'),
        ('t.F64.dir_n', TE, 'frames/F64/R5_ens/centre/test/dir_n', 'd'),
        ('t.F64.n_grow', TE, 'frames/F64/R5_ens/centre/test/n_tiles', 'd'),
        ('t.n', TE, 'meta/n_tiles', 'int,'),
    ]
    # the all-pixel R7-R6 bound rounds to -0.000 at three decimals
    out += [(f't.c.a.r7r6.{m}4', TE, f'contrasts/ALLPIX:full64:R7-R6/test/{m}', '+.4f') for m in ('delta', 'lo', 'hi')]
    cons = (('F64:centre:R5_ens-B_downwind_upslope', 'r5b3'), ('W48:centre:cr25_A_ens-R5_ens', 'crr5'),
            ('F64:centre:R6-R5', 'r6r5'), ('F64:centre:R7-R6', 'r7r6'), ('F64:centre:R7-R7b', 'r7r7b'),
            ('ALLPIX:full64:R6-R5', 'a.r6r5'), ('ALLPIX:full64:R7-R6', 'a.r7r6'), ('ALLPIX:full64:R7-R7b', 'a.r7r7b'))
    for c, k in cons:
        out += [(f't.c.{k}.{m}', TE, f'contrasts/{c}/test/{m}', 'signed3') for m in ('delta', 'lo', 'hi')]
        out += [(f't.c.{k}.p', TE, f'contrasts/{c}/test/p', '.3f')]
    for c, k in cons[2:]:
        out += [(f'd.c.{k}.{m}', V, f'contrasts/{c}/confirm/{m}', 'signed3') for m in ('delta', 'lo', 'hi')]
    for r, k in (('R1_s0', 'r1'), ('R3_s0', 'r3'), ('R4_s0', 'r4'), ('R5_ens', 'r5')):
        for crop in ('full64', 'crop32'):
            out += [
                (f'h.{k}.{crop}.{s}', src, f'frames/ALLPIX/{r}/{crop}/{s}/keras_pr_auc', '.4f')
                for s, src in (('test', TE), ('confirm', V), ('train', TR))
            ]
        out += [(f'h.{k}.crop32.sd', TE, f'frames/ALLPIX/{r}/crop32/test/keras_pr_auc_sd', '.4f')]
    out += [
        (f'h.r5.nocentre.{s}', src, f'frames/ALLPIX/R5_ens/full64_nocentre/{s}/keras_pr_auc', '.4f')
        for s, src in (('test', TE), ('confirm', V), ('train', TR))
    ]
    out += [
        ('h.base.full', TE, 'frames/ALLPIX/R1_s0/full64/test/base_rate', '.4f'),
        ('h.base.crop', TE, 'frames/ALLPIX/R1_s0/crop32/test/base_rate', '.4f'),
    ]
    out += [(f'h.pub.{k}', TE, f'meta/published/{k}', '.3f') for k in ('huot_nn', 'huot_persistence', 'huot_logreg')]
    return out

# text entries from reports/screening.txt
TP = [
    ('gbm.ap', '0.284', 'A fire-blind version of it (covariates only) still scores 0.284'),
    ('gbm.train', '0.030', 'the same fire-blind GBM fit on train scores 0.030 on val (base rate 0.014)'),
    ('gbm.base', '0.014', 'the same fire-blind GBM fit on train scores 0.030 on val (base rate 0.014)'),
]

# protocol constants: key, text, file that states it
C = [
    ('B', '2{,}000', 'docs/DECISIONS.md'),           # bootstrap resamples
    ('ci', '95', 'docs/DECISIONS.md'),               # percentile interval
    ('top20', '20', 'src/spread.py'),                  # recall_top20 crew budget
    ('r80', '0.8', 'src/spread.py'),                   # precision_at_recall r
    ('unseal', '2026-11-22T12:26:51Z', 'docs/DECISIONS.md'),   # the one TEST-UNSEAL line
]


def fmt(v, f):
    named = {
        'pct0': lambda: f'{100*v:.0f}',
        'pct1': lambda: f'{100*v:.1f}',
        'signed3': lambda: f'{v:+.3f}',
        'int,': lambda: f'{int(round(v)):,}',
    }
    return named[f]() if f in named else format(v, f)


def get(obj, parts):
    # keys may hold '/' themselves, so try the longest join first
    if not parts:
        return obj
    if isinstance(obj, list):
        return get(obj[int(parts[0])], parts[1:])
    n = next(n for n in range(len(parts), 0, -1) if '/'.join(parts[:n]) in obj)
    return get(obj['/'.join(parts[:n])], parts[n:])


def allrows(rep):
    """appendix table of every spread row: dev_confirm from val_rows.json (the ensemble where one exists, else s0),
    test band AP where final/test.json holds the row"""
    V, TE = f'{rep}/final/val.json', f'{rep}/final/test.json'
    rows, te = json.load(open(ROOT/ROWS)), json.load(open(ROOT/TE))['frames']['F64']
    have = {(src, ptr) for k, src, ptr, f in J+p6(rep)+p6_test(rep)}
    out = []
    for r in rows:
        mem = 'ens' if 'ens' in rows[r] else 's0'
        d = rows[r][mem]['centre']['confirm']
        t = r+'_ens' if mem == 'ens' else r
        # R1 has no direction (nan != nan), the table prints -- there
        out += [
            (f'all.{r}.{m}', ROWS, f'{r}/{mem}/centre/confirm/{m}', '.3f')
            for m in ('band_ap', 'f1', 'recall_top20', 'dir_within45', 'top1')
            if d[m] == d[m] and not (m == 'band_ap' and t in te)
        ]
        if t in te:
            # a row with a test number takes its dev AP from val.json (same value), under the key that already points
            # there if any
            twin = f'frames/F64/{t}/centre/confirm/band_ap'
            if (V, twin) not in have:
                out.append((f'all.{r}.band_ap', V, twin, '.3f'))
            out.append((f'all.{r}.test', TE, f'frames/F64/{t}/centre/test/band_ap', '.3f'))
    return out


CAP, TSV = 'analysis/cap_read.json', 'climb/results.tsv'
# old-metric screens: (key, [(run, same-seed base run)]); base = small U-Net, h flips, 15 epochs
SCR = [('lr', [('lr3e-3','base')]), ('wd', [('wd1e-2','base')]), ('ema', [('ema','base')]),
       ('focal', [('focal2','base'),('focal2_s1','base_s1'),('focal2_s2','base_s2')]),
       ('noaug', [('noaug_s0','base'),('noaug_s1','base_s1'),('noaug_s2','base_s2')]),
       ('v', [('v_s0','base'),('v_s1','base_s1'),('v_s2','base_s2')]),
       ('hv', [('hv','base'),('hv_s1','base_s1'),('hv_s2','base_s2')]), ('d4', [('d4','base')])]


def kparams(n):
    return f'{n/1e6:.2f}M' if n >= 1e6 else f'{n/1e3:.1f}k' if n >= 1e3 else str(n)


def hp():
    """hyperparameter tables: capacity/norm sweep (band AP on dev_confirm, 3-seed mean and paired delta vs w32 d4 BN),
    parameter counts from each run's metrics.json, and single-run old-metric screens (all-pixel AP on dev_confirm)"""
    out = []
    cap = json.load(open(ROOT/CAP))
    for k, v in cap.items():
        seeds = sorted(v)
        ap = sum(v[s]['confirm'] for s in seeds)/len(seeds)
        d = sum(v[s]['confirm']-cap['ctl'][s]['confirm'] for s in seeds)/len(seeds)
        n = artifact(f'climb/runs/cap_{"ref" if k == "ctl" else k}_s1/metrics.json')['params']
        out += [
            (f'cap.{k}.ap', f'{ap:.3f}', CAP),
            (f'cap.{k}.d', fmt(d, 'signed3'), CAP),
            (
                f'cap.{k}.params',
                kparams(n),
                RUN_META + f'#climb/runs/cap_{"ref" if k == "ctl" else k}_s1/metrics.json/params',
            ),
        ]
    paths = json.loads((ROOT/RUN_META).read_text())['sources']
    runs = {r: next(p for p in paths if p.startswith(f'runs/{r}/')) for r in ('R3','R4','R5','R11','R12','R13')}
    runs |= {'nca': 'climb/runs/sp_nca_s0/metrics.json', 'r34': 'climb/runs/r34_imnet_x2/metrics.json'}
    for r, source in runs.items():
        out.append((f'p.{r}', kparams(artifact(source)['params']), RUN_META+'#'+source))
    ap = {l.split('\t')[0]: float(l.split('\t')[2]) for l in open(ROOT/TSV)}   # col 3 = all-pixel AP on dev_confirm
    for k, pairs in SCR:
        d = sum(ap[a]-ap[b] for a, b in pairs)/len(pairs)
        out.append((f'scr.{k}', fmt(d,'signed3'), TSV))
    return [dict(key=k, text=t.replace('-','−'), kind='derived', source=s) for k, t, s in out]


def entries(rep='reports/p6'):
    out, cache = [], {}
    for key, src, ptr, f in J+p6(rep)+p6_test(rep)+allrows(rep):
        if src not in cache:
            cache[src] = artifact(src)
        text = fmt(get(cache[src], ptr.split('/')), f).replace('-', '−').replace(',', '{,}')
        out.append(
            dict(
                key=key,
                text=text,
                kind='json',
                source=RUN_META if src.startswith(('runs/', 'climb/runs/', 'conn/')) else src,
                pointer=('sources/' + src + '/' + ptr) if src.startswith(('runs/', 'climb/runs/', 'conn/')) else ptr,
                fmt=f,
            )
        )
    for key, record in json.loads((ROOT/TEXT_NUMBERS).read_text()).items():
        out.append(
            dict(
                key=key,
                text=record['text'],
                kind='text',
                source=TEXT_NUMBERS,
                pointer=key,
                producer=record['producer'],
                artifact=record['artifact'],
            )
        )
    src = 'reports/screening.txt'
    text = (ROOT/src).read_text()
    for key, value, find in TP:
        assert find in text and value in find, key
        out.append(dict(key=key, text=value, kind='text', source=src, find=find))
    out += [dict(key=key, text=text, kind='const', source=src) for key, text, src in C]
    return out+hp()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reports', default='reports/p6')
    ap.add_argument('--out', default='gen')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    E = entries(a.reports)
    tex = ['% generated by scripts/p6_report.py from the code repo artifacts; never edit by hand']
    tex += [f'\\expandafter\\def\\csname p6@{e["key"]}\\endcsname{{{e["text"]}}}' for e in E]
    (out/'numbers.tex').write_text('\n'.join(tex)+'\n')
    (out/'numbers.json').write_text(json.dumps(E, indent=1, ensure_ascii=False)+'\n')
    print(len(E), 'entries ->', out)
