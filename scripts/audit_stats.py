import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.constants import INPUT_FEATURES
from src.data import DATA_DIR, wind_to_angle


def size_summary(counts):
    edges = [0, 1, 6, 21, 101, 4097]
    return {'quantiles': dict(zip(('min', 'q25', 'median', 'q75', 'max'),
                                 np.quantile(counts, [0, .25, .5, .75, 1]).tolist())),
            'bins': ['0', '1-5', '6-20', '21-100', '>100'],
            'counts': np.histogram(counts, edges)[0].tolist()}


def crop_loss(x, y, side=45):
    theta = wind_to_angle(x).astype(np.float64)
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    row, col = np.mgrid[:64, :64]-31.5
    # count original fire centres, so interpolation cannot change the denominator
    rx, ry = c*col+s*row, -s*col+c*row
    keep = (rx >= -side/2) & (rx < side/2) & (ry >= -side/2) & (ry < side/2)
    fire = y == 1
    total = int(fire.sum())
    lost = int((fire & ~keep).sum())
    return {'side_px': side, 'fire_px': total, 'lost_fire_px': lost,
            'lost_pct': 100*lost/total if total else None,
            'convention': 'original pixel centres in rotated centred half-open square'}


def audit_split(split, data_dir=DATA_DIR):
    log_path = Path(data_dir)/'convert_log.json'
    conversion = json.loads(log_path.read_text()) if log_path.exists() else {}
    with np.load(Path(data_dir)/f'ndws_{split}.npz') as data:
        x = data['x']
        # the sealed test labels are never loaded, even for descriptive statistics
        y = data['y'] if split != 'test' else None
    prev = x[:, 11]
    stats = {'n_tiles': len(x), 'input_shape': list(x.shape), 'input_dtype': str(x.dtype),
             'frame': conversion.get(split, {}).get('frame', 'unrecorded'),
             'channels': {}, 'previous_fire_px': int((prev == 1).sum()),
             'previous_unknown_pct': 100*float((prev == -1).mean()),
             'previous_fire_size': size_summary((prev == 1).sum(axis=(1, 2))),
             'test_labels_sealed': split == 'test'}
    for i, name in enumerate(INPUT_FEATURES):
        channel = x[:, i]
        stats['channels'][name] = {'min': float(channel.min()), 'max': float(channel.max()),
                                   'mean': float(channel.mean(dtype=np.float64)),
                                   'std': float(channel.std(dtype=np.float64))}
    heat = None
    if y is not None:
        fire = y == 1
        known = y != -1
        sizes = fire.sum(axis=(1, 2))
        common = known & (prev != -1)
        delta = (fire & common).sum(axis=(1, 2))-((prev == 1) & common).sum(axis=(1, 2))
        stats.update({'fire_px': int(fire.sum()), 'known_px': int(known.sum()),
                      'fire_pct_known': 100*float(fire.sum()/known.sum()),
                      'unknown_pct': 100*float((~known).mean()),
                      'fire_size': size_summary(sizes),
                      'growing_tiles': int((delta > 0).sum()),
                      'shrinking_tiles': int((delta < 0).sum()),
                      'unchanged_tiles': int((delta == 0).sum()),
                      'growth_comparison': 'area difference on pixels observed in both masks',
                      'crop45': crop_loss(x, y)})
        heat = np.divide(fire.sum(axis=0), known.sum(axis=0),
                         out=np.zeros((64, 64)), where=known.sum(axis=0) > 0)
    else:
        stats.update(dict.fromkeys(('fire_px', 'known_px', 'fire_pct_known', 'unknown_pct',
                                    'fire_size', 'growing_tiles', 'shrinking_tiles',
                                    'unchanged_tiles', 'crop45')))
        stats['labels_deferred_reason'] = 'test labels sealed until make_tables.py after TEST-UNSEAL'
    return stats, heat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--out-dir', type=Path, default=Path('reports/audit'))
    parser.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'),
                        default=['train', 'val', 'test'])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report, heatmaps = {}, {}
    for split in args.splits:
        report[split], heat = audit_split(split, args.data_dir)
        if heat is not None:
            heatmaps[split] = heat
        crop = report[split].get('crop45') or {}
        print(f'{split}: N={report[split]["n_tiles"]}, crop45 lost_pct={crop.get("lost_pct", "sealed")}',
              flush=True)
    crops = {split: stats['crop45'] if not stats['test_labels_sealed'] else
             {'side_px': 45, 'fire_px': None, 'lost_fire_px': None, 'lost_pct': None,
              'reason': stats['labels_deferred_reason']} for split, stats in report.items()}
    for split, crop in crops.items():
        crop['frame'] = report[split]['frame']
    (args.out_dir/'A5_crop.json').write_text(json.dumps(crops, indent=2)+'\n')
    (args.out_dir/'A6_stats.json').write_text(json.dumps(report, indent=2)+'\n')
    lines = [
        (
            '| split | tiles | prev fire px | next fire px | fire % known | uncertain % | growing | shrinking | crop45'
            ' lost % |'
        ),
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for split, stats in report.items():
        sealed = stats['test_labels_sealed']
        values = [
            stats['n_tiles'],
            stats['previous_fire_px'],
            stats['fire_px'] if not sealed else 'sealed',
            f'{stats["fire_pct_known"]:.4f}' if not sealed else 'sealed',
            f'{stats["unknown_pct"]:.4f}' if not sealed else 'sealed',
            stats['growing_tiles'] if not sealed else 'sealed',
            stats['shrinking_tiles'] if not sealed else 'sealed',
            (
                f'{stats["crop45"]["lost_pct"]:.4f}'
                if not sealed and stats['crop45']['lost_pct'] is not None
                else 'sealed'
            ),
        ]
        lines.append('| '+split+' | '+' | '.join(map(str, values))+' |')
    lines += ['', 'Growth compares only pixels observed in both masks. Test labels remain sealed.',
              'Crop loss counts original fire pixel centres after wind alignment, inside a centred 45-pixel square.',
              'Centre-prior heat maps show fire fraction among observed pixels at each original-frame location.']
    lines += ['', 'Conversion frame: '+ '; '.join(f'{s}: {v["frame"]}' for s, v in report.items())+'.']
    (args.out_dir/'A6_stats.md').write_text('\n'.join(lines)+'\n')
    if heatmaps:
        fig, axes = plt.subplots(1, len(heatmaps), figsize=(5*len(heatmaps), 4), squeeze=False)
        vmax = max(heat.max() for heat in heatmaps.values())
        for ax, (split, heat) in zip(axes[0], heatmaps.items()):
            im = ax.imshow(heat, origin='upper', vmin=0, vmax=vmax, cmap='inferno')
            ylabel = 'row (0 = north)' if report[split]['frame'].startswith('row0=north') else 'row'
            ax.set(title=split, xlabel='column', ylabel=ylabel)
        fig.colorbar(im, ax=axes.ravel().tolist(), label='fire fraction of observed pixels')
        fig.savefig(args.out_dir/'A6_centre_prior.png', dpi=160, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    main()
