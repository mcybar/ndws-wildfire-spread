"""Classical NDWS baselines; selection and metrics use validation labels only."""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def persistence(x):
    return (x[:, 11] == 1).astype(np.float32)


def _shift(mask, dy, dx):
    h, w = mask.shape
    out = np.zeros_like(mask)
    if abs(dy) < h and abs(dx) < w:
        out[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)] = mask[
            max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)]
    return out


def advect(x, c):
    from src.data import tile_speed, wind_to_angle

    angle, speed = wind_to_angle(x), tile_speed(x)
    out = persistence(x)
    for i, (theta, vs) in enumerate(zip(angle, speed)):
        radius = int(np.ceil(c * vs))
        mask = out[i].copy()
        for k in range(1, radius + 1):
            # clockwise from north; array rows increase southward
            dy = int(np.rint(-k * np.cos(theta)))
            dx = int(np.rint(k * np.sin(theta)))
            out[i] = np.maximum(out[i], _shift(mask, dy, dx))
    return out


def _features(tile):
    from src.constants import DATA_STATS, INPUT_FEATURES

    tile = tile.astype(np.float32)
    channels = []
    for j in (0, 1, 2, 3, 4, 6, 7, 9, 10):
        lo, hi, mean, std = DATA_STATS[INPUT_FEATURES[j]]
        channels.append((np.clip(tile[j], lo, hi) - mean) / std)
    theta = np.deg2rad(tile[5] + 180)
    channels.extend((tile[8] * np.sin(theta) / 4,
                     tile[8] * np.cos(theta) / 4, tile[11]))
    padded = np.pad(np.stack(channels), ((0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return windows.transpose(1, 2, 0, 3, 4).reshape(-1, 108)


def logreg(x, y, max_samples=200_000, seed=0):
    """Fit on equal numbers of positive/negative observed training pixels."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    flat = y.reshape(-1)
    positive = np.flatnonzero(flat == 1)
    negative = np.flatnonzero(flat == 0)
    n = min(max_samples // 2, len(positive), len(negative))
    ids = np.concatenate((rng.choice(positive, n, replace=False),
                          rng.choice(negative, n, replace=False)))
    ids.sort()
    pixels = y.shape[-2] * y.shape[-1]
    tiles, locations = np.divmod(ids, pixels)
    features = np.empty((len(ids), 108), dtype=np.float32)
    for i in np.unique(tiles):
        selected = np.flatnonzero(tiles == i)
        features[selected] = _features(x[i])[locations[selected]]
    model = LogisticRegression(max_iter=500, solver="lbfgs", random_state=seed)
    model.fit(features, flat[ids])
    model.ndws_n_samples_ = len(ids)
    return model


def predict_logreg(model, x):
    out = np.empty((len(x), *x.shape[-2:]), dtype=np.float32)
    for i, tile in enumerate(x):
        out[i] = model.predict_proba(_features(tile))[:, 1].reshape(tile.shape[-2:])
    return out


def validation_metrics(p, y, prev):
    from src.metrics import (ap_new, ap_pooled, brier, dae, dae_summary, ece,
                             f1_opt_threshold, threshold_metrics)

    thr = f1_opt_threshold(p, y)
    result = threshold_metrics(p, y, thr)
    result["f1_at_val_thr"] = result.pop("f1")
    result.update(ap_pooled=ap_pooled(p, y), ap_new=ap_new(p, y, prev)[0],
                  thr=thr, ece=ece(p, y), brier=brier(p, y))
    direction = dae_summary(dae(p, y, prev))
    result.update(dae_median_deg=direction["median_deg"],
                  dae_within45=direction["within45"])
    return {k: float(v) if np.isfinite(v) else None for k, v in result.items()}


def main():
    from src.metrics import ap_pooled, threshold_metrics
    from src.utils import git_sha

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", choices=["R1", "R2", "R3"],
                        default=["R1", "R2", "R3"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=200_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--output", default="runs")
    args = parser.parse_args()
    data = Path(args.data_root) / "data"

    def load(split):
        with np.load(data / f"ndws_{split}.npz") as f:
            return f["x"], f["y"]

    xv, yv = load("val")
    # access only the test inputs, even when producing final probability maps
    with np.load(data / "ndws_test.npz") as archive:
        xt = archive["x"]
    if args.limit:
        xv, yv, xt = xv[:args.limit], yv[:args.limit], xt[:args.limit]
    train_x = train_y = None

    for row in args.rows:
        start = time.monotonic()
        config = {"row": row, "seed": args.seed, "limit": args.limit}
        params = 0
        model = None
        if row == "R1":
            pv, pt = persistence(xv), persistence(xt)
        elif row == "R2":
            candidates = [0, 0.5, 1, 1.5, 2, 3]
            scores = [ap_pooled(advect(xv, c), yv) for c in candidates]
            c = candidates[int(np.argmax(scores))]
            config.update(c=c, c_grid=candidates, val_ap_grid=scores, tuning_split="val")
            pv, pt = advect(xv, c), advect(xt, c)
        else:
            if train_x is None:
                train_x, train_y = load("train")
                if args.limit:
                    train_x, train_y = train_x[:args.limit], train_y[:args.limit]
            model = logreg(train_x, train_y, args.max_samples, args.seed)
            pv, pt = predict_logreg(model, xv), predict_logreg(model, xt)
            params = model.coef_.size + model.intercept_.size
            config.update(max_samples=args.max_samples, n_samples=model.ndws_n_samples_,
                          feature_channels="9 normalized continuous, u/4, v/4, prev",
                          neighborhood=3, padding=0)
        val = validation_metrics(pv, yv, xv[:, 11])
        result = dict(row=row, seed=args.seed, git_sha=git_sha(), device="cpu",
                      wall_s=time.monotonic() - start, epochs=0, best_epoch=0,
                      params=params, config=config, val=val,
                      curves=dict(epoch=[], train_loss=[], val_ap=[]))
        if row == "R1":
            if train_x is None:
                train_x, train_y = load("train")
                if args.limit:
                    train_x, train_y = train_x[:args.limit], train_y[:args.limit]
            gate = threshold_metrics(persistence(train_x), train_y, 0.5)
            result["A7"] = dict(split="train", decision="train persistence sanity check",
                                precision=float(gate["precision"]), recall=float(gate["recall"]),
                                passed=bool(0.30 <= gate["precision"] <= 0.42
                                            and 0.22 <= gate["recall"] <= 0.33))
            val_gate = threshold_metrics(pv, yv, 0.5)
            result["A7_val_reference"] = dict(split="val", strict=False,
                                              precision=float(val_gate["precision"]),
                                              recall=float(val_gate["recall"]))
        folder = Path(args.output) / row / f"s{args.seed}"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "probs_val.npy", pv.astype(np.float16))
        np.save(folder / "probs_test.npy", pt.astype(np.float16))
        if model is not None:
            np.savez(folder / "logreg.npz", coef=model.coef_, intercept=model.intercept_,
                     classes=model.classes_)
        (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
