"""shared helpers for the independent evals: repo paths, synthetic NDWS-like tiles, small references."""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('NDWS_ROOT') or Path(__file__).resolve().parent.parent)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PY = sys.executable
N_SPLIT = {'train': 14979, 'val': 1877, 'test': 1689}
FEATURES = ('elevation', 'pdsi', 'NDVI', 'pr', 'sph', 'th', 'tmmn', 'tmmx', 'vs', 'erc',
            'population', 'PrevFireMask')
CH = {n: i for i, n in enumerate(FEATURES)}
# continuous non-wind channels in Warp output order 0..8
CONT = ('elevation', 'pdsi', 'NDVI', 'pr', 'sph', 'tmmn', 'tmmx', 'erc', 'population')
TWO_PI = 2 * np.pi


def data_path(split):
    return ROOT / 'data' / f'ndws_{split}.npz'


def angdiff(a, b):
    """absolute circular difference in radians, in [0, pi]"""
    d = np.mod(np.asarray(a, np.float64) - np.asarray(b, np.float64) + np.pi, TWO_PI) - np.pi
    return np.abs(d)


def disk(center, radius, shape=(64, 64)):
    r, c = np.mgrid[:shape[0], :shape[1]]
    return (r - center[0]) ** 2 + (c - center[1]) ** 2 <= radius ** 2


def bearing_offset(bearing, dist, center=(31.5, 31.5)):
    """pixel (row, col) at `dist` px from `center` along a bearing clockwise from north (row 0 = north)"""
    return center[0] - dist * np.cos(bearing), center[1] + dist * np.sin(bearing)


def centroid_bearing(mask, center):
    """bearing (clockwise from north, row 0 = north) of the mask centroid seen from center, and its distance"""
    r, c = np.nonzero(mask)
    dr, dc = r.mean() - center[0], c.mean() - center[1]
    return np.arctan2(dc, -dr) % TWO_PI, np.hypot(dr, dc)


def _smooth_field(rng, n, lo, hi, k=10):
    # smooth random field: coarse noise upsampled bilinearly, like 1 km bicubic weather
    from scipy.ndimage import zoom
    v = zoom(rng.uniform(0, 1, (n, k, k)), (1, 64 / k, 64 / k), order=1)
    return lo + (hi - lo) * np.clip(v, 0, 1)


RANGES = {'elevation': (100., 2800.), 'pdsi': (-5., 5.), 'NDVI': (500., 9000.), 'pr': (0., 20.),
          'sph': (0.002, 0.014), 'tmmn': (262., 296.), 'tmmx': (276., 312.), 'erc': (5., 95.),
          'population': (0., 400.)}


def make_tiles(n=8, th=None, vs=None, th_noise=0., vs_noise=0.2, prev=None, y=None, seed=0):
    """synthetic raw-unit tiles in the stored 12-channel layout.

    th, vs: per-tile wind (FROM degrees, m/s); scalar, (n,) or None (random). th_noise: per-pixel
    smooth direction noise amplitude (deg). prev / y: bool or {-1,0,1} masks (n,64,64) or None
    (random central blob; y = blob grown by 2 px). returns x float16 (n,12,64,64), y int8 (n,64,64).
    """
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 12, 64, 64), np.float32)
    for name, (lo, hi) in RANGES.items():
        x[:, CH[name]] = _smooth_field(rng, n, lo, hi)
    th = rng.uniform(0, 360, n) if th is None else np.broadcast_to(np.asarray(th, np.float64), (n,))
    vs = rng.uniform(1, 6, n) if vs is None else np.broadcast_to(np.asarray(vs, np.float64), (n,))
    dth = _smooth_field(rng, n, -th_noise, th_noise) if th_noise else 0.
    x[:, CH['th']] = np.mod(th[:, None, None] + dth, 360.)
    dvs = _smooth_field(rng, n, -vs_noise, vs_noise) if vs_noise else 0.
    x[:, CH['vs']] = np.clip(vs[:, None, None] + dvs, 0, None)
    if prev is None:
        prev = np.zeros((n, 64, 64), np.int8)
        for i in range(n):
            rad = rng.uniform(3, 7)
            prev[i][disk(rng.uniform(26, 38, 2), rad)] = 1
    prev = np.asarray(prev).astype(np.int8)
    if y is None:
        y = np.zeros((n, 64, 64), np.int8)
        for i in range(n):
            r, c = np.nonzero(prev[i] == 1)
            if len(r):
                y[i][disk((r.mean(), c.mean()), np.sqrt(len(r) / np.pi) + 2)] = 1
        y[rng.uniform(size=y.shape) < 0.02] = -1
    x[:, CH['PrevFireMask']] = prev
    return x.astype(np.float16), np.asarray(y).astype(np.int8)


def normalize_ref(x, stats):
    """reference clip + z-score of the 9 continuous non-wind channels, float64"""
    out = []
    for name in CONT:
        lo, hi, mean, std = stats[name][:4]
        out.append((np.clip(x[:, CH[name]].astype(np.float64), lo, hi) - mean) / std)
    return np.stack(out, 1)


def find_key(obj, pred, path=()):
    """yield (path, value) for every dict key in a nested json object satisfying pred(key)"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if pred(str(k)):
                yield path + (k,), v
            yield from find_key(v, pred, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from find_key(v, pred, path + (i,))


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---- sandbox repo for make_tables (E-tables, E-firewall) ------------------------------------------

VAL_KEYS = ('ap_pooled', 'ap_new', 'f1_at_val_thr', 'thr', 'precision', 'recall', 'iou', 'area_ratio',
            'ece', 'brier', 'dae_median_deg', 'dae_within45')
SIGNAL = {'R5': 1.0, 'R6': 1.0, 'R7': 3.0}      # R7 clearly better than R6 on synthetic labels


def _probs(y, signal, seed):
    rng = np.random.default_rng(seed)
    logit = signal * (y == 1) + rng.normal(size=y.shape) - 3
    return (1 / (1 + np.exp(-logit))).astype(np.float16)


def build_sandbox(tmp, unseal=False, with_test_data=True, n=48):
    """copy src/, scripts/, configs/ into tmp and add synthetic data, groups and runs
    (R1 s0; R5/R6/R7 s0-2) so make_tables can run without real data or the real DECISIONS.md"""
    import shutil

    import yaml
    from sklearn.metrics import average_precision_score
    tmp = Path(tmp)
    for d in ('src', 'scripts', 'configs'):
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, tmp / d, ignore=shutil.ignore_patterns('__pycache__'))
    dec = (ROOT / 'docs' / 'DECISIONS.md')
    text = dec.read_text() if dec.exists() else '# DECISIONS\n'
    text = '\n'.join(l for l in text.splitlines() if 'TEST-UNSEAL' not in l) + '\n'
    if unseal:
        text += '\nTEST-UNSEAL: independent sandbox, synthetic data only\n'
    (tmp / 'docs').mkdir()
    (tmp / 'docs' / 'DECISIONS.md').write_text(text)
    (tmp / 'data' / 'splits').mkdir(parents=True)
    xy = {s: make_tiles(n, seed=k) for k, s in ((1, 'val'), (2, 'test'))}
    for s, (x, y) in xy.items():
        if s == 'val' or with_test_data:
            np.savez_compressed(tmp / 'data' / f'ndws_{s}.npz', x=x, y=y)
        (tmp / 'data' / 'splits' / f'groups_{s}.json').write_text(json.dumps([i // 2 for i in range(n)]))
    idx = np.arange(n)
    (tmp / 'data' / 'splits' / 'val_halves.json').write_text(json.dumps(
        {'val_search': idx[(idx // 2) % 2 == 0].tolist(), 'val_confirm': idx[(idx // 2) % 2 == 1].tolist()}))
    runs = [('R1', 0)] + [(r, s) for r in SIGNAL for s in range(3)]
    for row, seed in runs:
        d = tmp / 'runs' / row / f's{seed}'
        d.mkdir(parents=True)
        probs = {}
        for k, s in enumerate(('val', 'test')):
            x, y = xy[s]
            probs[s] = ((x[:, CH['PrevFireMask']] == 1).astype(np.float16) if row == 'R1'
                        else _probs(y, SIGNAL[row], 1000 * seed + 10 * k + len(row)))
            np.save(d / f'probs_{s}.npy', probs[s])
        x, y = xy['val']
        m = y != -1
        val = dict.fromkeys(VAL_KEYS, 0.5)
        val['ap_pooled'] = float(average_precision_score(y[m] == 1, probs['val'][m].astype(np.float32)))
        cfg = {'row': row, 'seed': seed, 'angle_mode': {'R5': 'none', 'R6': 'random', 'R7': 'aligned'}.get(row)}
        (d / 'config.yaml').write_text(yaml.safe_dump(cfg))
        (d / 'metrics.json').write_text(json.dumps({
            'row': row, 'seed': seed, 'git_sha': 'sandbox', 'device': 'cpu', 'wall_s': 1.0, 'epochs': 1,
            'best_epoch': 0, 'params': 0 if row == 'R1' else 2_000_000, 'config': cfg, 'val': val,
            'curves': {'epoch': [0], 'train_loss': [0.1], 'val_ap': [val['ap_pooled']]}}))
    return tmp


def clean_env(extra=None):
    """subprocess env for sandboxes: never inherit a root that points at the real repo/data"""
    env = {k: v for k, v in os.environ.items() if k not in ('NDWS_ROOT', 'NDWS_SEALED')}
    return {**env, **(extra or {})}


def run_module(mod, args, cwd, timeout=600, env=None):
    import subprocess
    return subprocess.run([PY, '-m', mod, *args], cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          env=clean_env(env))


def md_tables(text):
    """markdown tables in text -> list of (header_cells, {first_cell: cells})"""
    tables, block = [], []
    for line in text.splitlines() + ['']:
        if line.strip().startswith('|'):
            block.append([c.strip() for c in line.strip().strip('|').split('|')])
            continue
        if len(block) >= 3:
            body = [r for r in block[1:] if not all(set(c) <= set('-: ') for c in r)]
            tables.append((block[0], {r[0]: r for r in body}))
        block = []
    return tables


# ---- P6 (docs/DECISIONS.md v2, docs/DECISIONS.md) -------------------------------------------
# own definitions of the frames, ensembles and frozen rows: the evals recompute from the raw maps and
# labels with these, never with the script under test. src.spread / src.metrics are the trusted metrics.

P6DIR = ROOT / 'reports' / 'p6'
REF = P6DIR / 'final' / 'ref.json'
REPORT = Path(os.environ.get('NDWS_PAPER', 'paper'))  # external paper, explicitly configured
VAR = {'centre': dict(km=5, mask_centre=True), 'main': dict(km=5), 'km3': dict(km=3),
       'connected': dict(rule='connected'), 'km3_centre': dict(km=3, mask_centre=True),
       'connected_centre': dict(rule='connected', mask_centre=True)}
RULES = {'B_downwind': False, 'B_downwind_upslope': True}           # name -> terrain flag of S.fit_rule
P6_DIRS = {'bandhv': 'climb/runs/fin_bandhv_{}', 'cr25_A': 'climb/runs/fin_cr25_{}',
           'bandhv_pre': 'climb/runs/sp2_bandhv_{}', 'cr25_A_pre': 'climb/runs/cr25_A_{}'}
FIN = [P6_DIRS[m].format(f's{k}') for m in ('bandhv', 'cr25_A') for k in range(1, 6)]
# Recorded val_confirm anchors, centre variant, tolerance 1e-4.
ANCHOR = {'bandhv_pre:top3:F64': 0.2608, 'bandhv_pre:best:F64': 0.2616, 'bandhv_pre:top3:W48': 0.2699,
          'bandhv_pre:best:W48': 0.2708, 'cr25_A_pre:top3:W48': 0.2502, 'cr25_A_pre:best:W48': 0.2520,
          'R5:F64': 0.2536}
PHYS = ('elevation', 'pdsi', 'NDVI', 'pr', 'sph', 'tmmn', 'tmmx', 'erc', 'population', 'u', 'v', 'PrevFireMask')
ABL_GROUPS = {'fire': [11], 'terrain': [0], 'vegetation': [2], 'drought': [1, 9], 'weather': [3, 4, 6, 7],
              'wind': [5, 8], 'population': [10]}
BOOT_KEYS = ('ap_lo', 'ap_hi', 'lo', 'hi', 'p')                     # fields that move with --B


def once(fn):
    """lazy value shared by the tests of a file (a committed artifact, one rerun of a script). The outcome of the
    first call is remembered, failures and skips included: a missing artifact FAILS every test that needs it,
    where a fixture would report a setup error, and a broken script is not rerun once per test. Arguments
    (the tmp_path_factory fixture) only serve that first call"""
    import functools
    import pytest
    memo = []

    @functools.wraps(fn)
    def wrapper(*args):
        if not memo:
            try:
                memo.append((fn(*args), None))
            except (Exception, pytest.fail.Exception, pytest.skip.Exception) as e:
                memo.append((None, e))
        value, err = memo[0]
        if err is not None:
            raise err
        return value
    return wrapper


def artifact(path):
    """Require committed artifacts; skip optional local datasets and run files if absent."""
    import pytest
    if not Path(path).exists():
        try:
            relative = Path(path).absolute().relative_to(ROOT)
        except ValueError:
            relative = Path(path)
        if relative.parts[0] in {'data', 'runs', 'conn', 'climb'}:
            pytest.skip(f'optional real-data artifact missing: {relative}')
        pytest.fail(f'artifact missing: {path}', pytrace=False)
    return Path(path)


def pinned():
    """Load the committed ensemble reference."""
    import pytest
    if not REF.exists():
        pytest.skip(f'reference artifact missing: {REF}')
    return load_json(REF)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git(*args):
    import subprocess
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True)


def windows(n, c=48, seed=0):
    return np.random.default_rng(seed).integers(0, 65 - c, (n, 2))


def cut(a, off, c=48):
    """c x c window per tile of a (N,H,W) or (N,C,H,W) array; off[:,0] = row offset, off[:,1] = col offset"""
    r = np.arange(c)
    n = np.arange(len(a))[:, None, None]
    rows, cols = off[:, 0, None, None] + r[:, None], off[:, 1, None, None] + r[None]
    return a[n, rows, cols] if a.ndim == 3 else a.transpose(0, 2, 3, 1)[n, rows, cols].transpose(0, 3, 1, 2)


def window_labels(y, off, c=48):
    yc = y.copy()
    yc[:, 30:35, 29:34] = -1          # the centre 5x5 around (32,31), masked before the cut
    return cut(yc, off, c)


def sub(geo, idx):
    return {k: v[idx] for k, v in geo.items()}


def member_dir(name, tag):
    return P6_DIRS[name].format(tag) if name in P6_DIRS else f'runs/{name}/{tag}'


def seed_tags(name):
    return [f's{k}' for k in range(1, 6)] if name in P6_DIRS else [f's{k}' for k in range(5)]


def load_map(name, tag, split='val', kind='top3', root=ROOT):
    f = 'probs_val_best.npy' if kind == 'best' and name in P6_DIRS else f'probs_{split}.npy'
    return np.load(artifact(Path(root) / member_dir(name, tag) / f)).astype(np.float32)


def ens_map(name, split='val', kind='top3', root=ROOT):
    return np.mean([load_map(name, t, split, kind, root) for t in seed_tags(name)], 0)


class Scene:
    """one split in frames F64 (full tile) and W48 (seed-0 48x48 windows)"""

    def __init__(self, x, y):
        self.x, self.y, self.n = x, y, len(x)
        self.off = windows(self.n)
        self._frames, self._targets = {}, {}

    def frame(self, name):
        if name not in self._frames:
            from src import spread as S
            x, y = (self.x, self.y) if name == 'F64' else (cut(self.x, self.off), window_labels(self.y, self.off))
            prev = x[:, 11]
            self._frames[name] = dict(x=x, y=y, prev=prev, geo=S.geometry(prev))
        return self._frames[name]

    def kw(self, frame, variant):
        return dict(km=5) if frame == 'W48' else VAR[variant]      # W48 labels carry the centre mask already

    def target(self, frame='F64', variant='centre'):
        if (frame, variant) not in self._targets:
            from src import spread as S
            f = self.frame(frame)
            self._targets[frame, variant] = S.target(f['y'], f['prev'], f['geo'], **self.kw(frame, variant))
        return self._targets[frame, variant]

    def fit(self, p, frame):
        """a full-tile map cut to the frame (window maps of cr25_A pass through)"""
        return cut(p, self.off) if frame == 'W48' and p.shape[-1] == 64 else p

    def evaluate(self, p, frame, variant, idx, thr):
        from src import spread as S
        f = self.frame(frame)
        return S.evaluate(p[idx], f['y'][idx], f['prev'][idx], sub(f['geo'], idx), thr=thr, **self.kw(frame, variant))


class Val(Scene):
    """val arrays plus the search / confirm halves and the fire groups. `path`: another val npz with the
    same tiles (the spotting-filtered labels of conn/data)"""

    def __init__(self, path=None):
        with np.load(path or data_path('val')) as d:
            super().__init__(d['x'], d['y'])
        halves = load_json(ROOT / 'data' / 'splits' / 'val_halves.json')
        self.S, self.C = np.asarray(halves['val_search']), np.asarray(halves['val_confirm'])
        self.groups = np.asarray(load_json(ROOT / 'data' / 'splits' / 'groups_val.json'))

    def thr(self, p, frame='F64', variant='centre'):
        from src import spread as S
        return S.f1_threshold(p[self.S], self.target(frame, variant)[self.S])

    def ap(self, p, frame='F64', variant='centre', idx=None):
        from src.metrics import ap_pooled
        idx = self.C if idx is None else idx
        return ap_pooled(self.fit(p, frame)[idx], self.target(frame, variant)[idx])


def fit_rules(cache=None):
    """the two logistic rules of Table 3, fit on train as scripts/spread_eval.py does. The fit takes about a
    minute, so the coefficients are kept in the pytest cache, keyed by the train file"""
    from sklearn.linear_model import LogisticRegression
    from src import spread as S
    st = data_path('train').stat()
    key = f'p6/rules-{st.st_size}-{st.st_mtime_ns}'
    stored = cache.get(key, None) if cache is not None else None
    if stored is None:
        with np.load(data_path('train')) as d:
            xt, yt = d['x'], d['y']
        geo = S.geometry(xt[:, 11])
        fits = {n: S.fit_rule(xt, yt, geo, terrain) for n, terrain in RULES.items()}
        # float32 coefficients: python floats hold them exactly, so the rebuilt model predicts bit for bit
        stored = {n: dict(coef=m.coef_.tolist(), intercept=m.intercept_.tolist(), dtype=str(m.coef_.dtype))
                  for n, m in fits.items()}
        if cache is not None:
            cache.set(key, stored)
    models = {}
    for n, s in stored.items():
        m = LogisticRegression()
        m.coef_, m.intercept_ = np.asarray(s['coef'], s['dtype']), np.asarray(s['intercept'], s['dtype'])
        m.classes_ = np.array([0, 1])
        models[n] = m
    return models


def rule_map(models, name, x, geo):
    from src import spread as S
    if name == 'B_dist':
        return (1 / (1 + np.where(np.isfinite(geo['dist']), geo['dist'], 99))).astype(np.float32)
    return S.predict_rule(models[name], x, geo, RULES[name])


def row_map(row, scene, frame, split='val', rules=None, root=ROOT):
    """probability map of a scorer row id (`bandhv_ens`, `R5_s3`, `cr25_A_pre_s1`, `B_dist`) in a frame"""
    if row.startswith('B_'):
        f = scene.frame(frame)
        return rule_map(rules, row, f['x'], f['geo'])
    name, tag = row.rsplit('_', 1)
    p = ens_map(name, split, root=root) if tag == 'ens' else load_map(name, tag, split, root=root)
    return scene.fit(p, frame)


def frozen_rows():
    """P6-TEST-ROWS-v2 (D-029): frame -> row id -> set of variants or crops; and the contrast keys"""
    s15, s04 = [f's{k}' for k in range(1, 6)], [f's{k}' for k in range(5)]
    rules = ['B_dist', 'B_downwind', 'B_downwind_upslope']
    f64 = {r: set(VAR) for r in ['bandhv_ens', 'R5_ens', 'R6_ens', 'R7_ens', 'R7b_ens'] + rules}
    f64.update({f'bandhv_{s}': {'centre'} for s in s15})
    f64.update({f'{r}_{s}': {'centre'} for r in ('R5', 'R6', 'R7', 'R7b') for s in s04})
    w48 = {r: {'centre'} for r in ['bandhv_ens', 'cr25_A_ens', 'R5_ens'] + rules
           + [f'{m}_{s}' for m in ('bandhv', 'cr25_A') for s in s15]}
    crops = {'full64', 'full64_nocentre', 'crop32'}
    allpix = {r: set(crops) for r in ['R1_s0', 'R3_s0', 'R4_s0', 'R5_ens'] + [f'R5_{s}' for s in s04]}
    allpix.update({f'{r}_{s}': {'full64'} for r in ('R6', 'R7', 'R7b') for s in s04 + ['ens']})
    contrasts = (['F64:centre:bandhv_ens-R5_ens', 'F64:centre:bandhv_ens-B_downwind_upslope',
                  'F64:centre:R5_ens-B_downwind_upslope', 'W48:centre:bandhv_ens-cr25_A_ens',
                  'W48:centre:cr25_A_ens-R5_ens']
                 + [f'{f}:{pair}' for f in ('F64:centre', 'ALLPIX:full64') for pair in ('R6-R5', 'R7-R6', 'R7-R7b')])
    return {'F64': f64, 'W48': w48, 'ALLPIX': allpix}, set(contrasts)


def val_only_rows():
    """the `*_pre_*` rows and contrasts that val mode adds (D-033); never on test"""
    s15 = [f's{k}' for k in range(1, 6)]
    f64 = {'bandhv_pre_ens': set(VAR), **{f'bandhv_pre_{s}': {'centre'} for s in s15}}
    w48 = {r: {'centre'} for r in ['bandhv_pre_ens', 'cr25_A_pre_ens']
           + [f'{m}_pre_{s}' for m in ('bandhv', 'cr25_A') for s in s15]}
    return {'F64': f64, 'W48': w48}, {'F64:centre:bandhv_ens-bandhv_pre_ens', 'W48:centre:cr25_A_ens-cr25_A_pre_ens'}


def layout(doc):
    """row ids, variants / crops and subsets actually present in a p6_final output"""
    frames = {f: {r: set(v) for r, v in rows.items()} for f, rows in doc['frames'].items()}
    subsets = {s for rows in doc['frames'].values() for v in rows.values() for cell in v.values() for s in cell}
    subsets |= {s for c in doc['contrasts'].values() for s in c}
    return frames, set(doc['contrasts']), subsets


def json_diff(a, b, tol=0., skip=(), path='', rtol=0.):
    """paths where two json objects differ: numbers within tol + rtol*|b| (nan equals nan), keys in `skip` ignored"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f'{path}/{k}: only in one' for k in sorted(set(a) ^ set(b)) if k not in skip]
        for k in a.keys() & b.keys():
            if k not in skip:
                out += json_diff(a[k], b[k], tol, skip, f'{path}/{k}', rtol)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f'{path}: length {len(a)} vs {len(b)}']
        return [d for i, (u, v) in enumerate(zip(a, b)) for d in json_diff(u, v, tol, skip, f'{path}/{i}', rtol)]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if num(a) and num(b):
        same = (a != a and b != b) or a == b or abs(a - b) <= tol + rtol * abs(b)
        return [] if same else [f'{path}: {a!r} vs {b!r}']
    return [] if a == b else [f'{path}: {a!r} vs {b!r}']


def close(a, b, tol):
    return (a != a and b != b) or abs(a - b) <= tol


def p6_run(mod, args, timeout=900, env=None, cwd=None):
    """run a P6 script from the repo root on CPU; fails the eval with the tail of stderr on a non-zero exit"""
    res = run_module(
        mod, [str(a) for a in args], cwd=cwd or ROOT, timeout=timeout, env={'NDWS_DEVICE': 'cpu', **(env or {})}
    )
    assert res.returncode == 0, f'{mod} {" ".join(map(str, args))} exited {res.returncode}:\n{res.stderr[-3000:]}'
    return res


_AUDIT = r'''
import os, runpy, sys
fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_APPEND)
sys.addaudithook(lambda e, a: e == 'open' and os.write(fd, (str(a[0]) + '\n').encode()))
kind, target, sys.argv = sys.argv[2], sys.argv[3], sys.argv[3:]
if kind == '-m':
    runpy.run_module(target, run_name='__main__', alter_sys=True)
else:
    exec(target)
'''


def run_audited(kind, target, args, log, cwd=None, timeout=900, env=None):
    """run `python -m target args` (kind '-m') or a code string (kind '-c') and log every opened path"""
    import subprocess
    res = subprocess.run(
        [PY, '-c', _AUDIT, str(log), kind, target, *map(str, args)],
        cwd=cwd or ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=clean_env({'NDWS_DEVICE': 'cpu', **(env or {})}),
    )
    opened = Path(log).read_text().splitlines() if Path(log).exists() else []
    return res, opened


def pdf_pages(path):
    import subprocess
    info = subprocess.check_output(['pdfinfo', str(path)], text=True)
    return int(next(l.split()[1] for l in info.splitlines() if l.startswith('Pages:')))


def infer_states(member, x, states='topk', root=ROOT):
    """own CPU inference of a climb member: one hv-TTA probability map per saved state
    (`topk`: the three states of model_topk.pt, best first; `best`: model.pt)"""
    import torch
    from src.train64 import build, features, predict, to_phys
    d = Path(root) / member
    info = load_json(d / 'metrics.json')
    if 'config' in info:
        from src.train import make_model
        from src.evaluate import predict as predict_canvas
        assert states == 'best', 'canvas models have one best-epoch checkpoint'
        cfg = info['config']
        model = make_model(cfg, info['seed']).eval()
        model.load_state_dict(torch.load(d / 'ckpt.pt', map_location='cpu', weights_only=False)['best_model'])
        return [predict_canvas(model, x, cfg, torch.device('cpu'))]
    cfg = load_json(d / 'metrics.json')['cfg']
    X = torch.as_tensor(np.ascontiguousarray(x))
    model = build(cfg, features(to_phys(X[:2]), cfg['feats']).shape[1])
    sds = (
        torch.load(d / 'model_topk.pt', map_location='cpu')
        if states == 'topk'
        else [torch.load(d / 'model.pt', map_location='cpu')]
    )
    out = []
    for sd in sds:
        model.load_state_dict(sd)
        out.append(predict(model, X, cfg))
    return out


def keras_pr_auc_ref(p, y, n=200):
    """independent tf.keras.metrics.AUC(curve='PR', num_thresholds=200, summation_method='interpolation'):
    counts from one sort of the scores, then the Davis-Goadrich interpolation of the TF source"""
    keep = np.asarray(y) != -1
    s, lab = np.asarray(p)[keep].astype(np.float64), np.asarray(y)[keep] == 1
    thr = np.concatenate([[-1e-7], np.arange(1, n - 1) / (n - 1), [1 + 1e-7]])
    order = np.argsort(s, kind='stable')
    s, lab = s[order], lab[order]
    above = len(s) - np.searchsorted(s, thr, side='right')         # predictions strictly above each threshold
    cpos = np.concatenate([[0], np.cumsum(lab)])
    tp = (cpos[-1] - cpos[len(s) - above]).astype(np.float64)
    pp, fn = above.astype(np.float64), cpos[-1] - tp
    dtp, dp = tp[:-1] - tp[1:], pp[:-1] - pp[1:]
    slope = np.divide(dtp, dp, out=np.zeros_like(dtp), where=dp > 0)
    icpt = tp[1:] - slope * pp[1:]
    both = (pp[:-1] > 0) & (pp[1:] > 0)
    ratio = np.divide(pp[:-1], pp[1:], out=np.ones_like(dtp), where=both)
    den = tp[1:] + fn[1:]
    return float(np.sum(np.divide(slope * (dtp + icpt * np.log(ratio)), den, out=np.zeros_like(dtp), where=den > 0)))


def build_p6_sandbox(tmp, y_test=None, unseal=True, links=('runs', 'climb')):
    """scratch root for `p6_final --root` (E-P6-40, E-P6-44): real train / val data and runs through symlinks,
    `data/ndws_test.npz` = real test inputs with the labels given here (never the real ones; None = no `y`
    key at all), its own docs/DECISIONS.md, and the committed manifest. Returns (root, unseal line)"""
    tmp = Path(tmp)
    line = 'TEST-UNSEAL: 2026-11-22T00:00:00 · P6 · independent sandbox, synthetic labels only'
    (tmp / 'docs').mkdir(parents=True)
    (tmp / 'docs' / 'DECISIONS.md').write_text('# DECISIONS (sandbox)\n' + (f'\n{line}\n' if unseal else ''))
    for name in links:
        (tmp / name).symlink_to(ROOT / name)
    (tmp / 'data').mkdir()
    for name in ('ndws_train.npz', 'ndws_val.npz', 'splits'):
        (tmp / 'data' / name).symlink_to(ROOT / 'data' / name)
    with np.load(data_path('test')) as d:
        x = d['x']                                   # inputs only; the label key is never touched
    arrays = dict(x=x) if y_test is None else dict(x=x, y=y_test(x) if callable(y_test) else y_test)
    np.savez(tmp / 'data' / 'ndws_test.npz', **arrays)
    (tmp / 'reports' / 'p6' / 'final').mkdir(parents=True)
    (tmp / 'reports' / 'spread').symlink_to(ROOT / 'reports' / 'spread')
    for name in ('infer_manifest.json', 'ref.json', 'test_windows.json', 'val.json'):
        if (P6DIR / 'final' / name).exists():
            (tmp / 'reports' / 'p6' / 'final' / name).write_bytes((P6DIR / 'final' / name).read_bytes())
    return tmp, line


def synthetic_test_labels(x, seed=0):
    """labels made from test inputs only: today's fire grown by 2 px, with seeded flips and some unknowns"""
    from scipy.ndimage import binary_dilation
    rng = np.random.default_rng(seed)
    prev = x[:, 11] == 1
    grown = binary_dilation(prev, structure=np.ones((1, 3, 3), bool), iterations=2)
    near = binary_dilation(prev, structure=np.ones((1, 3, 3), bool), iterations=6)
    u = rng.random(prev.shape)
    y = np.where(grown, u < 0.6, near & (u < 0.08)).astype(np.int8)
    y[rng.random(prev.shape) < 0.02] = -1
    return y


def tree_state(*dirs):
    """(path, size, mtime) of every file under the given repo directories, to prove a run wrote nothing there"""
    out = {}
    for d in dirs:
        for p in (ROOT / d).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                st = p.stat()
                out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


def build_code_sandbox(tmp, val_y=None):
    """scratch copy of the repo for scripts that take no --root (they resolve paths from their own location):
    code copied, runs linked, `data/ndws_val.npz` = real inputs with the labels given here, no test npz.
    A one-commit git repo, because every P6 script records `git_sha`"""
    import shutil
    import subprocess
    tmp = Path(tmp)
    for d in ('src', 'scripts', 'reports'):
        shutil.copytree(ROOT / d, tmp / d, ignore=shutil.ignore_patterns('__pycache__'))
    (tmp / 'climb').mkdir()
    for name in ('runs', 'climb/runs'):
        (tmp / name).symlink_to(ROOT / name)
    (tmp / 'data').mkdir()
    for name in ('ndws_train.npz', 'splits'):
        (tmp / 'data' / name).symlink_to(ROOT / 'data' / name)
    write_val(tmp, val_y)
    subprocess.run(
        'git init -q && git -c user.name=independent -c user.email=independent@local commit -q --allow-empty -m'
        ' sandbox',
        shell=True,
        cwd=tmp,
        check=True,
        capture_output=True,
    )
    return tmp


def write_val(sandbox, val_y=None):
    with np.load(data_path('val')) as d:
        x, y = d['x'], d['y']
    np.savez(Path(sandbox) / 'data' / 'ndws_val.npz', x=x, y=y if val_y is None else val_y)
