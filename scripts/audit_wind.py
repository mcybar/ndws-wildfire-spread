"""A1/A4 wind audits on training labels only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import binomtest


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def circular_mean(theta, weight):
    mass = weight.sum()
    u, v = (weight * np.sin(theta)).sum(), (weight * np.cos(theta)).sum()
    if mass == 0 or np.hypot(u, v) / mass < 1e-8:
        return np.nan
    return np.arctan2(u, v) % (2 * np.pi)


def circular_std(theta, weight):
    mass = weight.sum()
    if mass == 0:
        return np.nan
    r = np.hypot((weight * np.sin(theta)).sum(),
                 (weight * np.cos(theta)).sum()) / mass
    return np.rad2deg(np.sqrt(-2 * np.log(np.clip(r, 1e-15, 1))))


def growth_angles(x, y, min_new=5):
    angle = np.full(len(x), np.nan)
    counts = np.zeros(len(x), dtype=int)
    for i in range(len(x)):
        old = np.argwhere(x[i, 11] == 1)
        new = np.argwhere((y[i] == 1) & (x[i, 11] == 0))
        counts[i] = len(new)
        if len(old) and len(new) >= min_new:
            dy, dx = new.mean(axis=0) - old.mean(axis=0)
            if np.hypot(dy, dx) >= 1:
                angle[i] = np.arctan2(dx, -dy) % (2 * np.pi)
    return angle, counts


def describe(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, median_deg=None, p90_deg=None, p95_deg=None)
    return dict(n=len(values), median_deg=float(np.median(values)),
                p90_deg=float(np.percentile(values, 90)),
                p95_deg=float(np.percentile(values, 95)))


def rose_stats(growth, wind, rng, n_perm=200):
    delta = wrap(growth - wind)
    edges = np.linspace(-np.pi, np.pi, 19)
    n = len(delta)
    result = dict(n=n, edges_deg=np.rad2deg(edges).tolist(),
                  counts=np.histogram(delta, edges)[0].tolist())
    if not n:
        result.update(downwind_fraction=None, downwind_ci95=None,
                      permutation_mean=None, permutation_ci95=None,
                      permutation_p_ge_observed=None)
        return result
    k = int(np.count_nonzero(np.abs(delta) < np.pi / 2))
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    null = np.array([np.mean(np.abs(wrap(growth - rng.permutation(wind))) < np.pi / 2)
                     for _ in range(n_perm)])
    result.update(downwind_fraction=k / n, downwind_ci95=[float(ci.low), float(ci.high)],
                  permutation_mean=float(null.mean()),
                  permutation_ci95=np.quantile(null, [0.025, 0.975]).tolist(),
                  permutation_p_ge_observed=float((1 + (null >= k / n).sum()) / (n_perm + 1)))
    return result


def audit(x, y, n_perm=200, seed=0):
    from src.data import tile_speed, wind_to_angle

    rng = np.random.default_rng(seed)
    speed, wind = tile_speed(x), wind_to_angle(x)
    growth, counts = growth_angles(x, y)
    spread = np.empty(len(x))
    weighted_spread = np.empty(len(x))
    front_difference = np.full(len(x), np.nan)
    valid_wind = np.zeros(len(x), dtype=bool)
    for i, tile in enumerate(x):
        theta = np.deg2rad(tile[5].astype(np.float64) + 180)
        weight = tile[8].astype(np.float64)
        mean = circular_mean(theta, weight)
        valid_wind[i] = np.isfinite(mean)
        spread[i] = circular_std(theta, (weight > 0).astype(float))
        weighted_spread[i] = circular_std(theta, weight)
        old = tile[11] == 1
        if old.any() and valid_wind[i]:
            front = distance_transform_edt(~old) <= 5
            front_mean = circular_mean(theta, weight * front)
            front_difference[i] = abs(np.rad2deg(wrap(front_mean - mean)))

    cuts = np.quantile(speed, [1 / 3, 2 / 3])
    terciles = np.searchsorted(cuts, speed, side="right")
    eligible = np.isfinite(growth) & valid_wind
    strata = {}
    masks = dict(all=eligible)
    masks.update({name: eligible & (terciles == i)
                  for i, name in enumerate(("low", "middle", "high"))})
    masks["high_new20"] = eligible & (terciles == 2) & (counts >= 20)
    for name, keep in masks.items():
        strata[name] = dict(to=rose_stats(growth[keep], wind[keep], rng, n_perm),
                            raw_th=rose_stats(growth[keep], wrap(wind[keep] - np.pi),
                                              rng, n_perm))
    report = dict(split="train", n_tiles=len(x), seed=seed, n_perm=n_perm,
                  A1=dict(speed_tercile_edges=cuts.tolist(), strata=strata,
                          n_excluded=int((~eligible).sum()),
                          n_invalid_wind=int((~valid_wind).sum()),
                          min_new=5, min_growth_distance_px=1,
                          permutation="wind shuffled within each reported stratum"),
                  A4=dict(within_tile_circular_std=describe(spread),
                          speed_weighted_circular_std=describe(weighted_spread),
                          tile_front_abs_difference=describe(front_difference),
                          n_front_excluded=int(np.isnan(front_difference).sum()),
                          front_radius_px=5,
                          note="zero-speed pixels omitted; tile/front means speed weighted"))
    return report, (spread, front_difference)


def figures(report, distributions, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), subplot_kw=dict(projection="polar"))
    for j, name in enumerate(("low", "middle", "high")):
        for i, convention in enumerate(("raw_th", "to")):
            stats = report["A1"]["strata"][name][convention]
            edges = np.deg2rad(stats["edges_deg"])
            axes[i, j].bar((edges[1:] + edges[:-1]) / 2, stats["counts"],
                           width=np.diff(edges), alpha=0.7)
            axes[i, j].set_theta_zero_location("N")
            axes[i, j].set_theta_direction(-1)
            axes[i, j].set_title(f"{name}: {convention}, n={stats['n']}")
    fig.tight_layout()
    fig.savefig(out / "A1_growth_wind_rose.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, values, title in zip(axes, distributions,
                                 ("within-tile circular std", "tile vs 5-px fire-front mean")):
        values = values[np.isfinite(values)]
        ax.hist(values, bins=40)
        ax.set(xlabel="degrees", ylabel="tiles", title=title)
    fig.tight_layout()
    fig.savefig(out / "A4_wind_variability.png", dpi=160)
    plt.close(fig)


def main():
    from src.data import load_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-perm", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, default=Path("reports/audit"))
    args = parser.parse_args()
    x, y = load_split("train")
    if args.limit:
        x, y = x[:args.limit], y[:args.limit]
    report, distributions = audit(x, y, args.n_perm, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "A1_A4_wind.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    figures(report, distributions, args.out)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
