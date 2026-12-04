import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import torch

from src.data import Warp, tile_speed, wind_to_angle


REPO = Path(__file__).resolve().parents[1]
MASK_COLORS = ListedColormap(['#bcbcbc', '#fffaf0', '#cc3311'])
MASK_NORM = BoundaryNorm([-1.5, -.5, .5, 1.5], 3)


def _save(fig, out, name, tight=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'{name}.pdf'
    fig.savefig(path, bbox_inches='tight' if tight else None, metadata={'CreationDate': None})
    plt.close(fig)
    print(path)
    return path


def _image(ax, image, title, mask=False, **kw):
    if mask:
        kw.update(cmap=MASK_COLORS, norm=MASK_NORM)
    artist = ax.imshow(image, origin='upper', interpolation='nearest', **kw)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return artist


def _arrow(ax, angle, size=64):
    # bearings are clockwise from north; image rows increase southward
    center = (size-1)/2
    ax.annotate('', xy=(center+12*np.sin(angle), center-12*np.cos(angle)),
                xytext=(center, center),
                arrowprops=dict(arrowstyle='->', color='#0077bb', lw=2))


def select_tiles(x, y, n=4):
    speed = tile_speed(x)
    new = ((y == 1) & (x[:, 11] == 0)).sum(axis=(1, 2))
    windy = speed >= np.quantile(speed, 2/3)
    eligible = np.flatnonzero(windy & (new > 0) & (x[:, 11] == 1).any(axis=(1, 2)))
    # descending observed growth, then ascending index; never inspect predictions
    return eligible[np.lexsort((eligible, -new[eligible]))][:n]


def _prediction(path, shape):
    if not path.exists():
        return None
    p = np.load(path, mmap_mode='r')
    if p.shape != shape:
        print(f'skip {path}: shape {p.shape} != validation {shape} (subset run)')
        return None
    return p


def fig1_pipeline(x, y, tile, runs, out):
    angle = wind_to_angle(x[tile:tile+1])[0]
    theta = torch.tensor([angle])
    flip = torch.zeros(1, dtype=torch.bool)
    warp = Warp(device='cpu')
    aligned = warp.inputs(torch.tensor(x[tile:tile+1].astype(np.float32)), theta, flip)[0].numpy()
    label = warp.labels(torch.tensor(y[tile:tile+1]), theta, flip)[0].numpy()
    prob_path = Path(runs)/'R7'/'s0'/'probs_val.npy'
    prediction = _prediction(prob_path, y.shape)
    has_r7 = prediction is not None
    fig, axes = plt.subplots(1, 5 if has_r7 else 4, figsize=(6.9, 2.0))
    _image(axes[0], x[tile, 2], 'NDVI + wind TO', cmap='YlGn')
    if (x[tile, 11] == 1).any():
        axes[0].contour(x[tile, 11] == 1, levels=[.5], colors=['#cc3311'], linewidths=.7)
    _arrow(axes[0], angle)
    _image(axes[1], np.ma.masked_where(aligned[12] == 0, aligned[2]),
           'aligned NDVI\n96-px canvas', cmap='YlGn')
    axes[1].contour(aligned[12], levels=[.5], colors=['#0077bb'], linewidths=.8)
    u, v = aligned[9:11][:, aligned[12] > 0].mean(axis=1)
    _arrow(axes[1], np.arctan2(u, v), size=96)
    _image(axes[2], label, 'aligned label', mask=True)
    _image(axes[3], y[tile], 'original label', mask=True)
    if has_r7:
        # saved probabilities already underwent inverse warp in evaluate.py
        p = prediction[tile]
        artist = _image(axes[4], p, 'R7 probability', cmap='magma', vmin=0, vmax=1)
        if (y[tile] == 1).any():
            axes[4].contour(y[tile] == 1, levels=[.5], colors=['#00ccaa'], linewidths=.7)
        fig.colorbar(artist, ax=axes[4], fraction=.046).ax.tick_params(labelsize=8)
    suffix = '' if has_r7 else '; R7 prediction pending'
    fig.suptitle(f'val (selection set), tile {tile}; north = up{suffix}', fontsize=9)
    fig.text(.5, .04, 'gray: unknown/pad; cream: no fire; red: fire; blue outline: validity',
             ha='center', fontsize=8)
    fig.subplots_adjust(left=.015, right=.94, bottom=.18, top=.76, wspace=.25)
    return _save(fig, out, 'fig1_pipeline', tight=False)


def _downwind_points(ax, report, compact=False):
    for i, convention in enumerate(('to', 'raw_th')):
        for j, name in enumerate(('low', 'middle', 'high')):
            stats = report['A1']['strata'][name][convention]
            if stats['downwind_fraction'] is None:
                continue
            pos = j+(-.16 if i == 0 else .16)
            color = '#0077bb' if i == 0 else '#ee7733'
            low, high = stats['permutation_ci95']
            ax.fill_between([pos-.12, pos+.12], low, high, color=color, alpha=.25,
                            label='permutation 95% band' if not compact and (i, j) == (0, 0) else None)
            ci = np.asarray(stats['downwind_ci95'])
            mean = stats['downwind_fraction']
            ax.errorbar(pos, mean, yerr=[[mean-ci[0]], [ci[1]-mean]], fmt='o', color=color,
                        capsize=3, label=(('TO', 'raw th')[i] if compact else convention) if j == 0 else None)
            ax.plot([pos-.1, pos+.1], [stats['permutation_mean']]*2, color=color, lw=1)


def fig_rose(root, out):
    path = Path(root)/'reports'/'audit'/'A1_A4_wind.json'
    if not path.exists():
        print('skip fig_rose: A1 audit missing')
        return None
    report = json.loads(path.read_text())
    fig = plt.figure(figsize=(11, 9))
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, .8])
    for j, name in enumerate(('low', 'middle', 'high')):
        stratum = report['A1']['strata'][name]
        for i, convention in enumerate(('to', 'raw_th')):
            stats = stratum[convention]
            ax = fig.add_subplot(grid[i, j], projection='polar')
            edges = np.deg2rad(stats['edges_deg'])
            counts = np.asarray(stats['counts'])/max(stats['n'], 1)
            ax.bar((edges[1:]+edges[:-1])/2, counts, width=np.diff(edges),
                   color='#0077bb' if i == 0 else '#ee7733', alpha=.8)
            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
            ax.set_title(f'{name} wind, {convention}, n={stats["n"]}', fontsize=9, pad=16)
            ax.tick_params(labelsize=7)
    ax = fig.add_subplot(grid[2, :])
    _downwind_points(ax, report)
    ax.set_xticks([0, 1, 2], ['low', 'middle', 'high'])
    ax.set_ylabel('fraction within ±90°')
    ax.set_xlabel('wind-speed tercile; bars = binomial 95% CI; shading = permutation null')
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'A1: {report["split"]}; growth bearing relative to wind (0° = same direction)\n'
                 'radius = fraction of tiles per angular bin', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .96), h_pad=2)
    return _save(fig, out, 'fig_rose')


def fig_rose_ci(root, out):
    path = Path(root)/'reports'/'audit'/'A1_A4_wind.json'
    if not path.exists():
        print('skip fig_rose_ci: A1 audit missing')
        return None
    report = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    _downwind_points(ax, report, compact=True)
    ax.set_xticks([0, 1, 2], ['low', 'middle', 'high'])
    ax.set_xlabel('wind-speed tercile', fontsize=8)
    ax.set_ylabel('downwind fraction (±90°)', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2, borderaxespad=0)
    ax.grid(axis='y', alpha=.2)
    fig.text(.5, .025, 'bars: binomial 95% CI; shade: null 95%\nshort lines: permutation mean', ha='center', fontsize=8)
    fig.subplots_adjust(left=.20, right=.98, bottom=.29, top=.80)
    return _save(fig, out, 'fig_rose_ci', tight=False)


def fig_curves(runs, out, shape=None, rows=('R5', 'R6', 'R7', 'R7b')):
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    count = 0
    for path in sorted(Path(runs).glob('*/s0/metrics.json')):
        if path.parent.parent.name not in rows:
            continue
        record = json.loads(path.read_text())
        prob_path = path.parent/'probs_val.npy'
        if not prob_path.exists():
            continue
        if shape is not None:
            if _prediction(prob_path, shape) is None:
                continue
        curves = record.get('curves', {})
        epochs, ap = curves.get('epoch', []), curves.get('val_ap', [])
        if len(epochs) and len(epochs) == len(ap):
            ax.plot(epochs, ap, label=path.parent.parent.name)
            count += 1
    if count == 0:
        plt.close(fig)
        print('skip fig_curves: no completed s0 learning curves')
        return None
    ax.set_xlabel('epoch', fontsize=8)
    ax.set_ylabel('val pooled AP', fontsize=8)
    ax.set_title('val (selection set), seed 0', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    return _save(fig, out, 'fig_curves', tight=False)


def fig_loss(runs, out, row='R5'):
    paths = sorted(Path(runs).glob(f'{row}/s*/metrics.json'))
    curves = [json.loads(p.read_text()) for p in paths]
    curves = [(r['curves'], r.get('best_epoch')) for r in curves if len(r.get('curves', {}).get('train_loss', []))]
    if not curves:
        print(f'skip fig_loss: no {row} learning curves')
        return None
    fig, a = plt.subplots(figsize=(3.3, 2.0))
    b = a.twinx()
    for i, (c, best) in enumerate(curves):
        a.plot(c['epoch'], c['train_loss'], color='C0', alpha=.6, lw=1, label='train loss' if i == 0 else None)
        b.plot(c['epoch'], c['val_ap'], color='C1', alpha=.6, lw=1, label='dev pixel AUC-PR' if i == 0 else None)
        if best in c['epoch']:
            j = c['epoch'].index(best)
            b.plot(best, c['val_ap'][j], 'o', color='C3', ms=3, label='selected epoch' if i == 0 else None)
    a.set_ylim(.015, .045)  # epoch 1 (0.07-0.12) off-scale, else the plateau is flat
    b.set_ylim(.18, .32)  # keeps the AP curves above the loss curves
    a.set_xlabel('epoch', fontsize=8)
    a.set_ylabel('train loss (all-pixel BCE)', fontsize=8, color='C0')
    b.set_ylabel('dev pixel AUC-PR', fontsize=8, color='C1')
    for ax in (a, b):
        ax.tick_params(labelsize=7)
    a.grid(alpha=.2)
    h = [x for ax in (a, b) for x in ax.get_legend_handles_labels()[0]]
    a.legend(
        h,
        [x.get_label() for x in h],
        fontsize=6.5,
        loc='lower right',
        framealpha=0.9,
        ncol=3,
        handlelength=1.2,
        columnspacing=0.8,
    )
    fig.tight_layout()
    return _save(fig, out, 'fig_loss')


def fig_training(runs, out, rows=(('R4', 'R4 Huot et al.', 'C7'), ('R5', 'R5 U-Net', 'C0'))):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.1))
    for row, name, col in rows:
        recs = [json.loads(p.read_text()) for p in sorted(Path(runs).glob(f'{row}/s*/metrics.json'))]
        for i, r in enumerate(recs):
            c, best = r['curves'], r['best_epoch']
            a.plot(c['epoch'], c['train_loss'], color=col, alpha=.7, lw=1, label=name if i == 0 else None)
            b.plot(c['epoch'], c['val_ap'], color=col, alpha=.7, lw=1)
            b.plot(
                best,
                c['val_ap'][c['epoch'].index(best)],
                'o',
                color='C3',
                ms=3,
                label='selected epoch' if (row, i) == (rows[-1][0], 0) else None,
            )
    a.set_ylim(.022, .045)  # epoch 1 (0.06-0.07) off-scale, else the rest is flat
    a.set_ylabel('train loss (all-pixel BCE)', fontsize=8)
    b.set_ylabel('dev all-pixel AP', fontsize=8)
    for ax in (a, b):
        ax.set_xlabel('epoch', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc='best')
    fig.tight_layout()
    return _save(fig, out, 'fig_training')


def fig_qual(x, y, tiles, runs, out):
    if len(tiles) == 0:
        print('skip fig_qual: no growing tiles with previous fire in windy tercile')
        return None
    predictions = {row: _prediction(Path(runs)/row/'s0'/'probs_val.npy', y.shape)
                   for row in ('R6', 'R7')}
    angles = wind_to_angle(x[tiles])
    speed = tile_speed(x[tiles])
    fig, axes = plt.subplots(len(tiles), 4, figsize=(10, 2.5*len(tiles)), squeeze=False)
    for i, tile in enumerate(tiles):
        new = np.count_nonzero((y[tile] == 1) & (x[tile, 11] == 0))
        _image(axes[i, 0], x[tile, 11], f'tile {tile}: prev + wind TO', mask=True)
        _arrow(axes[i, 0], angles[i])
        _image(axes[i, 1], y[tile], f'next-day label; new={new}', mask=True)
        for j, row in enumerate(('R6', 'R7'), start=2):
            if predictions[row] is not None:
                artist = _image(axes[i, j], predictions[row][tile], f'{row}/s0 probability',
                                cmap='magma', vmin=0, vmax=1)
                fig.colorbar(artist, ax=axes[i, j], fraction=.046)
            else:
                axes[i, j].text(.5, .5, f'{row}/s0 pending', ha='center', va='center')
                axes[i, j].set_axis_off()
        axes[i, 0].set_ylabel(f'{speed[i]:.2f} m/s', fontsize=9)
    fig.suptitle('val (selection set): largest observed growth in upper wind-speed tercile; ties by tile index',
                 fontsize=10)
    fig.text(
        0.5,
        0.01,
        'fixed selection independent of predictions; masks: gray unknown, cream no fire, red fire; north = up',
        ha='center',
        fontsize=8,
    )
    fig.tight_layout(rect=(0, .035, 1, .96))
    return _save(fig, out, 'fig_qual')


def fig_strat(root, out):
    path = Path(root)/'reports'/'matrix'/'tables'/'val.md'
    if not path.exists():
        print('skip fig_strat: make_tables val.md missing')
        return None
    table = path.read_text()
    rows = [line.split('|')[1].strip() for line in table.splitlines()
            if line.startswith('| ')][2:]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.set_axis_off()
    ax.text(.5, .7, 'stratification pending', ha='center', fontsize=16)
    ax.text(.5, .45, 'make_tables val (selection set) output loaded\n'
            +'available rows: '+', '.join(rows), ha='center', wrap=True)
    ax.text(.5, .15, 'v0 tables contain pooled metrics only; no stratum estimates or CIs yet',
            ha='center', fontsize=9)
    return _save(fig, out, 'fig_strat')


def make_figures(root=None, out_dir=None, rows=('R5', 'R6', 'R7', 'R7b')):
    root = Path(root if root is not None else os.environ.get('NDWS_ROOT', REPO))
    out = Path(out_dir) if out_dir is not None else root/'reports'/'matrix'/'figures'
    runs = root/'runs'
    path = root/'data'/'ndws_val.npz'
    x = y = None
    if path.exists():
        with np.load(path) as data:
            x, y = data['x'], data['y']
    results = [
        fig_rose(root, out),
        fig_rose_ci(root, out),
        fig_curves(runs, out, None if y is None else y.shape, rows),
        fig_loss(runs, out),
        fig_training(runs, out),
        fig_strat(root, out),
    ]
    if y is not None:
        tiles = select_tiles(x, y)
        tile = int(tiles[0]) if len(tiles) else 0
        if not len(tiles):
            print('pipeline fallback: tile 0; no growing tile with previous fire in windy tercile')
        results += [fig1_pipeline(x, y, tile, runs, out), fig_qual(x, y, tiles, runs, out)]
        print(f'fixed qualitative val indices: {tiles.tolist()}')
    else:
        print('skip pipeline/qual: validation data missing')
    return [path for path in results if path is not None]


def main():
    parser = argparse.ArgumentParser(description='Validation-only research figures; skip unavailable runs.')
    parser.add_argument('--root', default=None, help='data/run root (default: NDWS_ROOT or repo root)')
    parser.add_argument(
        '--out-dir', help='PDF output directory (default: root/reports/matrix/figures; follows NDWS_ROOT)'
    )
    parser.add_argument('--rows', nargs='+', default=['R5', 'R6', 'R7', 'R7b'],
                        help='seed-0 learning-curve rows (default: R5 R6 R7 R7b)')
    parser.add_argument(
        '--only-training', action='store_true', help='render only the paper learning curves (no data arrays)'
    )
    args = vars(parser.parse_args())
    if args.pop('only_training'):
        root = Path(args['root'] or os.environ.get('NDWS_ROOT', REPO))
        fig_training(root/'runs', Path(args['out_dir'] or root/'reports/figures'))
    else:
        make_figures(**args)


if __name__ == '__main__':
    main()
