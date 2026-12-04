"""Audit terrain overlap without labels; save summary statistics and separate split IDs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import time
from scipy.spatial import cKDTree


class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return int(i)

    def union(self, i, j):
        i, j = self.find(i), self.find(j)
        self.parent[max(i, j)] = min(i, j)


def _tables(elevation):
    a = elevation.astype(np.float64)
    return tuple(np.pad(v.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
                 for v in (a, a * a))


def _rectangle(table, y0, y1, x0, x1):
    return table[:, y1, x1] - table[:, y0, x1] - table[:, y1, x0] + table[:, y0, x0]


def _features(tables, y0, y1, x0, x1, std_floor):
    count = (y1 - y0) * (x1 - x0)
    total = _rectangle(tables[0], y0, y1, x0, x1)
    square = _rectangle(tables[1], y0, y1, x0, x1)
    valid = square / count - (total / count) ** 2 >= std_floor ** 2 - 1e-8
    ys = np.linspace(y0, y1, 5, dtype=int)
    xs = np.linspace(x0, x1, 5, dtype=int)
    # sum(abs(block-sum differences))/overlap size <= pixel MAE
    features = np.stack([_rectangle(tables[0], ys[i], ys[i + 1], xs[j], xs[j + 1]) / count
                         for i in range(4) for j in range(4)], axis=1)
    return np.flatnonzero(valid), features[valid]


def _overlap(a, b, dy, dx):
    h, w = a.shape
    return (a[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)],
            b[max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)])


def overlap_match(a, b, max_shift=32, std_floor=5, max_mae=1):
    h, w = a.shape
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            x, y = _overlap(a, b, dy, dx)
            if x.size < h * w / 2:
                continue
            if min(x.std(dtype=np.float64), y.std(dtype=np.float64)) < std_floor:
                continue
            mae = float(np.abs(x.astype(np.float64) - y).mean())
            if mae <= max_mae:
                return dict(mean_abs_elevation_m=mae, overlap_pixels=x.size, shift=[dy, dx])
    return None


def make_groups(elevation, max_mae=1, std_floor=5, max_shift=32,
                input_hashes=None, split_sizes=None):
    n = len(elevation)
    uf = UnionFind(n)
    std = elevation.std(axis=(1, 2), dtype=np.float64)
    valid = std >= std_floor / np.sqrt(2)
    seen, representatives = {}, []
    exact_matches = 0
    if input_hashes is not None:
        for i, key in enumerate(input_hashes):
            if key in seen:
                uf.union(i, seen[key])
                exact_matches += 1
            else:
                seen[key] = i
        seen = {}
    for i in np.flatnonzero(std > 0):
        key = hashlib.sha256(np.asarray(elevation[i], dtype="<f4").tobytes()).digest()
        if key in seen:
            exact_matches += int(uf.find(i) != uf.find(seen[key]))
            uf.union(i, seen[key])
        else:
            seen[key] = i
            if valid[i]:
                representatives.append(i)
    reps = np.asarray(representatives, dtype=int)
    exact_roots = np.array([uf.find(i) for i in range(n)])
    hashes = [hashlib.sha256(np.asarray(tile, dtype="<f4").tobytes()).digest()
              for tile in elevation]
    bounded_neighbors = {int(root): {int(root)} for root in np.unique(exact_roots)}
    terrain = elevation[reps]
    tables = _tables(terrain)
    h, w = elevation.shape[1:]
    shifts = [(dy, dx) for dy in range(max_shift + 1)
              for dx in range(0 if dy == 0 else -max_shift, max_shift + 1)
              if (h - dy) * (w - abs(dx)) >= h * w / 2]
    matches, pairs, n_candidates = [], set(), 0
    started = time.monotonic()
    print(f"A3: {len(reps)} unique rasters, {len(shifts)} lossless shifts", flush=True)
    for step, (dy, dx) in enumerate(shifts):
        ia, fa = _features(tables, dy, h, max(0, dx), min(w, w + dx), std_floor)
        ib, fb = _features(tables, 0, h - dy, max(0, -dx), min(w, w - dx), std_floor)
        neighbors = cKDTree(fb).query_ball_point(fa, max_mae + 1e-8, p=1, workers=4)
        for k, hits in enumerate(neighbors):
            i = int(ia[k])
            js = ib[hits]
            if dy == 0 and dx == 0:
                js = js[js > i]
            n_candidates += len(js)
            pending = [int(j) for j in js if j != i]
            if not pending:
                continue
            a = terrain[i, dy:h, max(0, dx):min(w, w + dx)]
            for start in range(0, len(pending), 128):
                batch = np.asarray(pending[start:start + 128])
                b = terrain[batch, :h - dy, max(0, -dx):min(w, w - dx)]
                maes = np.abs(b.astype(np.float64) - a).mean(axis=(1, 2))
                for j, mae in zip(batch[maes <= max_mae], maes[maes <= max_mae]):
                    u, v = int(reps[i]), int(reps[j])
                    uf.union(u, v)
                    bounded = max(abs(dy), abs(dx)) <= 16
                    if bounded:
                        ru, rv = int(exact_roots[u]), int(exact_roots[v])
                        bounded_neighbors[ru].add(rv)
                        bounded_neighbors[rv].add(ru)
                    pair = tuple(sorted((u, v)))
                    if (pair, bounded) not in pairs:
                        pairs.add((pair, bounded))
                        matches.append(dict(i=u, j=v, mean_abs_elevation_m=float(mae),
                                            overlap_pixels=a.size, shift=[dy, dx],
                                            leader_relation=bounded))
        if step % 50 == 0 or step == len(shifts) - 1:
            print(
                f"A3: shifts {step + 1}/{len(shifts)}, candidates={n_candidates}, matches={len(matches)},"
                f" seconds={time.monotonic() - started:.1f}",
                flush=True,
            )
    transitive = np.array([uf.find(i) for i in range(n)])
    groups = np.empty(n, dtype=int)
    leaders, rank = {}, {}
    scope = np.repeat(np.arange(len(split_sizes)), split_sizes) if split_sizes else np.zeros(n, dtype=int)
    for i in sorted(range(n), key=lambda i: (hashes[i], i)):
        root = int(exact_roots[i])
        choices = [leaders[(scope[i], r)] for r in bounded_neighbors[root]
                   if (scope[i], r) in leaders]
        if choices:
            groups[i] = min(choices, key=rank.__getitem__)
        else:
            groups[i] = i
            leaders[(scope[i], root)] = i
            rank[i] = len(rank)
    n_valid = int(valid.sum())
    report = dict(
        n_tiles=n,
        n_groups=len(np.unique(groups)),
        exact_hash_matches=exact_matches,
        n_unique_nonflat=len(reps),
        n_candidates=n_candidates,
        n_overlap_matches=len({p for p, bounded in pairs}),
        n_overlap_witnesses=len(matches),
        leader_scope="per split" if split_sizes else "all tiles",
        transitive_components=dict(
            n_groups=len(np.unique(transitive)),
            largest_group=max(Counter(transitive).values(), default=0),
            group_size_distribution=dict(sorted(Counter(Counter(transitive).values()).items())),
            group_ids=transitive.tolist(),
        ),
        exact_group_ids=exact_roots.tolist(),
        leader_shift_px=16,
        leader_ids=sorted(rank, key=rank.__getitem__),
        n_floor_skipped_tiles=n - n_valid,
        n_floor_skipped_pairs=n * (n - 1) // 2 - n_valid * (n_valid - 1) // 2,
        std_floor_m=std_floor,
        max_mean_abs_elevation_m=max_mae,
        min_overlap_fraction=0.5,
        max_shift_px=max_shift,
        group_size_distribution=dict(sorted(Counter(Counter(groups).values()).items())),
        matches=matches,
        method=(
            "within each split, elevation-hash ordered first-matching leader, shift <=16px; exact"
            " full-input/nonconstant elevation hashes retained; transitive components separately at <=32px; lossless"
            " 4x4 block-sum L1 screen, overlap >=50%, both overlap std >=5m, raw MAE <=1m"
        ),
        caveat=(
            "terrain groups are proxies for fire groups; non-transitive leader groups retain residual cross-group"
            " overlap and do not prove split independence; constant terrain alone never merges tiles"
        ),
    )
    return groups, report


def validation_halves(groups, seed=0):
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(unique))
    order = order[np.argsort(-counts[order], kind="stable")]
    halves = [[], []]
    sizes = [0, 0]
    for k in order:
        side = int(np.argmin(sizes))
        indices = np.flatnonzero(groups == unique[k]).tolist()
        halves[side].extend(indices)
        sizes[side] += len(indices)
    return dict(val_search=sorted(halves[0]), val_confirm=sorted(halves[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports/audit"))
    parser.add_argument("--std-floor", type=float, default=5)
    parser.add_argument("--max-mae", type=float, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    splits = ("train", "val", "test")
    arrays, sizes, input_hashes = [], [], []
    for split in splits:
        with np.load(args.data_dir / f"ndws_{split}.npz") as archive:
            # labels, including test labels, are never opened by this audit
            x = archive["x"]
            input_hashes.extend(hashlib.sha256(tile.tobytes()).digest() for tile in x)
            elevation = x[:, 0]
            arrays.append(elevation.astype(np.float32))
            sizes.append(len(elevation))
    groups, report = make_groups(
        np.concatenate(arrays), args.max_mae, args.std_floor, input_hashes=input_hashes, split_sizes=sizes
    )
    offsets = np.cumsum([0] + sizes)
    largest = max(Counter(groups).values())
    split_groups = {split: groups[offsets[i]:offsets[i + 1]] for i, split in enumerate(splits)}
    halves = validation_halves(split_groups["val"], args.seed)
    trusted = (all(len(np.unique(g)) >= 200 for g in split_groups.values())
               and 0.48 * sizes[1] <= len(halves["val_search"]) <= 0.52 * sizes[1])
    suffix = "" if trusted else ".blocked"
    report.update(status="review" if trusted else "blocked", groups_trusted=trusted,
                  largest_group=largest,
                  group_size_gate="one group per tile, >=200 groups per split, val halves 50 +/-2% with no split group")
    out = args.data_dir / "splits"
    out.mkdir(parents=True, exist_ok=True)
    report["splits"] = {}
    transitive = np.asarray(report["transitive_components"]["group_ids"])
    exact = np.asarray(report["exact_group_ids"])
    split_ids = np.repeat(np.arange(3), sizes)
    exact_split_counts = {int(root): np.bincount(split_ids[exact == root], minlength=3)
                          for root in np.unique(exact)}
    edge_counts = Counter()
    for counts in exact_split_counts.values():
        for i in range(3):
            for j in range(i + 1, 3):
                edge_counts[f"{splits[i]}-{splits[j]}"] += int(counts[i] * counts[j])
    verified_pairs = {tuple(sorted((m["i"], m["j"]))) for m in report["matches"]}
    residual_pairs = 0
    for u, v in verified_pairs:
        cu, cv = exact_split_counts[int(exact[u])], exact_split_counts[int(exact[v])]
        for i in range(3):
            for j in range(i + 1, 3):
                edge_counts[f"{splits[i]}-{splits[j]}"] += int(cu[i] * cv[j] + cv[i] * cu[j])
        residual_pairs += int(groups[u] != groups[v])
    report["verified_cross_split_edge_counts"] = dict(edge_counts)
    report["n_verified_representative_pairs"] = len(verified_pairs)
    report["residual_cross_leader_representative_pairs"] = residual_pairs
    for i, split in enumerate(splits):
        g = groups[offsets[i]:offsets[i + 1]]
        split_groups[split] = g
        (out / f"groups_{split}{suffix}.json").write_text(json.dumps(g.tolist()) + "\n")
        other = np.concatenate((groups[:offsets[i]], groups[offsets[i + 1]:]))
        affected = np.flatnonzero(np.isin(g, other)).tolist()
        report["splits"][split] = dict(n_tiles=len(g), n_groups=len(np.unique(g)),
                                        n_cross_split_affected=len(affected),
                                        group_size_distribution=dict(sorted(Counter(Counter(g).values()).items())))
        tg = transitive[offsets[i]:offsets[i + 1]]
        tother = np.concatenate((transitive[:offsets[i]], transitive[offsets[i + 1]:]))
        report["splits"][split]["transitive_components"] = dict(
            n_groups=len(np.unique(tg)), largest_group=max(Counter(tg).values()),
            n_cross_split_affected=int(np.isin(tg, tother).sum()),
            group_size_distribution=dict(sorted(Counter(Counter(tg).values()).items())))
    (out / f"val_halves{suffix}.json").write_text(json.dumps(halves, indent=2) + "\n")
    report["split_file_sha256"] = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                                    for name in [f"groups_{s}{suffix}.json" for s in splits]
                                    + [f"val_halves{suffix}.json"]}
    report.update(wall_s=time.monotonic() - started, seed=args.seed, val_search_n=len(halves["val_search"]),
                  val_confirm_n=len(halves["val_confirm"]),
                  test_fire_pixel_fraction=None,
                  test_fire_pixel_fraction_status="deferred until test unsealing by make_tables.py")
    # Full group IDs and overlap witnesses are only needed above to derive counts.
    # Canonical leader assignments and validation halves are saved in data/splits.
    for key in ("matches", "exact_group_ids", "leader_ids"):
        report.pop(key)
    report["transitive_components"].pop("group_ids")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "A3_leakage.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {k: v for k, v in report.items()
               if k != "splits"}
    print(json.dumps(summary, allow_nan=False))
    if not trusted:
        raise SystemExit("A3 blocked: group/half gate failed; outputs quarantined as .blocked.json")


if __name__ == "__main__":
    main()
