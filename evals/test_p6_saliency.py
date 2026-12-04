"""E-P6-31 (C-2): the saliency numbers are gradients of the stated objective (sum of logits over the target cells
of the tile, w.r.t. the physical input q = to_phys(X); per channel |g| * sd, averaged over the five best-epoch
members). E-P6-32 (C-3): the qualitative tiles follow the fixed quantile rule, no hand picking.
Checkpoint construction follows D-033."""
import numpy as np

from helpers import (
    P6DIR,
    P6_DIRS,
    PHYS,
    ROOT,
    artifact,
    close,
    ens_map,
    json_diff,
    load_json,
    once,
    p6_run,
    pdf_pages,
    pinned,
    seed_tags,
)

FRAMES = {'R5': 'F64', 'cr25_A': 'W48'}
# Channel-group ablations in the names of the to_phys channels (wind = u + v)
GROUPS = dict(fire=['PrevFireMask'], terrain=['elevation'], vegetation=['NDVI'], drought=['pdsi', 'erc'],
              weather=['pr', 'sph', 'tmmn', 'tmmx'], wind=['u', 'v'], population=['population'])


@once
def _committed():
    pinned()
    return load_json(artifact(P6DIR / 'saliency' / 'saliency.json'))


@once
def _reruns(tmp_path_factory):
    pinned()
    artifact(ROOT / 'scripts' / 'p6_saliency.py')
    outs = [tmp_path_factory.mktemp('p6_saliency') for _ in range(2)]
    for out in outs:
        p6_run(
            'scripts.p6_saliency',
            ['--models', ','.join(FRAMES), '--tiles', 32, '--out', out, '--figs', out],
            timeout=600,
        )
    return [load_json(artifact(out / 'saliency.json')) for out in outs], outs[0]


def _saliency(name, x, t):
    """scripts.p6_saliency.saliency(name, X, t) -> (N,12,H,W); the contract does not say numpy or torch for X"""
    import torch
    pinned()
    artifact(ROOT / 'scripts' / 'p6_saliency.py')
    from scripts.p6_saliency import saliency
    try:
        out = saliency(name, x, t)
    except (TypeError, AttributeError):
        out = saliency(name, torch.as_tensor(np.ascontiguousarray(x)), t)
    return out.detach().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out)


def _grad(member, x, t, double=False):
    """own d(sum of logits over t != -1) / dq for one member, best checkpoint, single un-flipped view"""
    import torch
    from src.train64 import build, features, to_phys
    cfg = load_json(ROOT / member / 'metrics.json')['cfg']
    X = torch.as_tensor(np.ascontiguousarray(x))
    model = build(cfg, features(to_phys(X[:2]), cfg['feats']).shape[1])
    model.load_state_dict(torch.load(ROOT / member / 'model.pt', map_location='cpu'))
    model.eval()
    q = to_phys(X)
    if double:
        q, model = q.double(), model.double()
    mask = torch.as_tensor(t != -1)
    obj = lambda z: (model(features(z, cfg['feats']))[:, 0] * mask).sum()
    q.requires_grad_(True)
    g, = torch.autograd.grad(obj(q), q)
    return q.detach(), g, obj


# ---- E-P6-31 --------------------------------------------------------------------------------------

def test_e31_saliency_is_the_gradient_of_the_stated_objective(p6val):
    import torch
    from src.train64 import to_phys
    pinned()
    v = p6val
    idx = v.C[:4]
    x, t = v.x[idx], v.target()[idx]
    members = [P6_DIRS['bandhv'].format(s) for s in seed_tags('bandhv')]
    # 1. the independent's gradient of one member is the directional derivative of the objective (float64 copy, central
    # difference)
    q, g, obj = _grad(members[0], x, t, double=True)
    sd4 = q.std((0, 2, 3), keepdim=True)
    for seed in range(3):
        d = torch.as_tensor(np.random.default_rng(seed).normal(size=tuple(q.shape))) * sd4
        d[:, 11:] = 0                          # PrevFireMask enters the net through `== 1`: no derivative there
        with torch.no_grad():
            fd = float((obj(q + 1e-6 * d) - obj(q - 1e-6 * d)) / 2e-6)
        an = float((g * d).sum())
        assert abs(fd - an) <= 0.02 * abs(
            an
        ), f'independent gradient fails its own finite-difference check: {fd} vs {an}'
    # 2. saliency() = mean over the five members of |g|, times the channel sd over val_confirm (channels 0..10)
    own = np.mean([_grad(m, x, t)[1].abs().numpy()[:, :12] for m in members], 0)
    sd = to_phys(torch.as_tensor(np.ascontiguousarray(v.x[v.C]))).std((0, 2, 3)).numpy()[:12]
    got = _saliency('bandhv', x, t)
    assert got.shape == (4, 12, 64, 64), got.shape
    want = own * sd[None, :, None, None]
    for c in range(11):
        scale = want[:, c].max()
        err = np.abs(got[:, c] - want[:, c]).max()
        assert (
            err <= 2e-2 * scale
        ), f'channel {PHYS[c]}: saliency differs from |d objective / dq| * sd by {err / scale:.3f} of its maximum'


def test_e31_saliency_output(p6val):
    """shape (N,12,H,W), non-negative, and no channel is zero everywhere (today's fire included: a literal
    gradient through `prev == 1` is zero, so the implementation must make that channel differentiable)"""
    v = p6val
    idx = v.C[:4]
    for name, frame in FRAMES.items():
        x, t = v.frame(frame)['x'][idx], v.target(frame)[idx]
        s = _saliency(name, x, t)
        assert s.shape == (4, 12) + x.shape[-2:] and np.isfinite(s).all() and (s >= 0).all(), f'{name}: {s.shape}'
        dead = [PHYS[c] for c in range(12) if not (s[:, c] > 0).any()]
        assert not dead, f'{name}: saliency is zero everywhere for {dead}'
        assert np.array_equal(s, _saliency(name, x, t)), f'{name}: saliency() is not deterministic'


def test_e31_shares(tmp_path_factory):
    docs, _ = _reruns(tmp_path_factory)
    for doc in docs + [_committed()]:
        assert sorted(doc['rows']) == sorted(FRAMES)
        for name, row in doc['rows'].items():
            ch, gr = row['channel_share'], row['group_share']
            assert sorted(ch) == sorted(PHYS), f'{name}: channels {sorted(ch)}'
            assert sorted(gr) == sorted(GROUPS), f'{name}: groups {sorted(gr)}'
            assert abs(sum(ch.values()) - 1) <= 1e-6 and abs(sum(gr.values()) - 1) <= 1e-6 and min(ch.values()) >= 0
            bad = {
                g: (gr[g], sum(ch[c] for c in GROUPS[g]))
                for g in GROUPS
                if not close(gr[g], sum(ch[c] for c in GROUPS[g]), 1e-9)
            }
            assert not bad, f'{name}: group shares are not sums of their channel shares: {bad}'


def test_e31_subset_rerun_is_deterministic(tmp_path_factory):
    (a, b), _ = _reruns(tmp_path_factory)
    diff = json_diff(a, b, skip=('meta',), rtol=1e-9)
    assert not diff, 'two --tiles 32 runs differ:\n' + '\n'.join(diff[:10])


def test_e31_committed_distance_profile():
    doc = _committed()
    assert doc['meta']['split'] == 'val_confirm' and doc['meta'].get('objective') and doc['meta'].get('norm')
    for name, row in doc['rows'].items():
        by = np.asarray(row['by_fire_dist'], np.float64)
        assert by.shape == (21,) and np.isfinite(by).all() and (by >= 0).all(), f'{name}: by_fire_dist {by.shape}'
        assert (
            by[:3].mean() > by[15:].mean()
        ), f'{name}: saliency within 2 px of the fire {by[:3].mean()} does not exceed 15 px and beyond {by[15:].mean()}'


def test_e31_figure(tmp_path_factory):
    pinned()
    assert pdf_pages(artifact(P6DIR / 'figs' / 'fig_saliency.pdf')) >= 1
    _, out = _reruns(tmp_path_factory)
    artifact(out / 'fig_saliency.pdf')


# ---- E-P6-32 --------------------------------------------------------------------------------------

def test_e32_tiles_follow_the_fixed_rule(p6val):
    from src.data import tile_speed
    from src.metrics import ap_pooled
    pinned()
    doc, v = load_json(artifact(P6DIR / 'saliency' / 'qual_tiles.json')), p6val
    t, p, wind = v.target(), ens_map('R5'), tile_speed(v.x)
    n_new = (t == 1).sum((1, 2))
    elig = np.sort(v.C[n_new[v.C] >= 20])
    ap = np.array([ap_pooled(p[i], t[i]) for i in elig])
    ranked = elig[np.lexsort((elig, ap))]                    # ascending AP, ties by tile index
    picks = [int(ranked[int(np.floor(q * (len(ranked) - 1)))]) for q in (0.1, 0.5, 0.9)]
    rest = np.array([i for i in elig if i not in picks])
    picks.append(int(rest[np.lexsort((rest, -wind[rest]))][0]))
    tiles = doc['tiles']
    assert doc['n_eligible'] == len(elig) and doc.get('rule')
    assert [r['role'] for r in tiles] == ['p10', 'p50', 'p90', 'windy']
    assert [r['idx'] for r in tiles] == picks, f'tiles {[r["idx"] for r in tiles]} vs the rule {picks}'
    assert len(set(picks)) == 4 and set(picks) <= set(v.C.tolist())
    by = dict(zip(elig.tolist(), ap))
    for r in tiles:
        assert (
            abs(r['tile_ap'] - by[r['idx']]) <= 1e-6
            and r['n_new'] == n_new[r['idx']]
            and abs(r['wind'] - wind[r['idx']]) <= 1e-5
        ), r


def test_e32_figure_and_no_test_data():
    pinned()
    fig = artifact(P6DIR / 'figs' / 'fig_qual.pdf')
    assert pdf_pages(fig) == 1 and fig.stat().st_size > 20_000, f'{fig}: {fig.stat().st_size} bytes'
    text = artifact(ROOT / 'scripts' / 'p6_qual.py').read_text()
    hits = [w for w in ('ndws_test', 'probs_test', "'test'", '"test"', 'groups_test') if w in text]
    assert not hits, f'scripts/p6_qual.py refers to test data: {hits}'
