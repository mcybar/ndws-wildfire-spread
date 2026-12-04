"""Snapshot report-only metadata from local training runs (no arrays or weights).
Usage: python -m scripts.snapshot_run_meta [--root .] [--out reports/run_meta.json]
"""
import argparse
import json
from pathlib import Path

METRICS = [
    'runs/R5/s0/metrics.json',
    'climb/runs/cap_ref_s1/metrics.json',
    'climb/runs/cap_w16_s1/metrics.json',
    'climb/runs/cap_w48_s1/metrics.json',
    'climb/runs/cap_w64_s1/metrics.json',
    'climb/runs/cap_d3_s1/metrics.json',
    'climb/runs/cap_d5_s1/metrics.json',
    'climb/runs/cap_d6_s1/metrics.json',
    'climb/runs/cap_nonorm_s1/metrics.json',
    'climb/runs/cap_gn_s1/metrics.json',
    'climb/runs/cap_ln_s1/metrics.json',
    'runs/R3/s0/metrics.json',
    'runs/R4/s0/metrics.json',
    'runs/R11/s0/metrics.json',
    'runs/R12/s0/metrics.json',
    'runs/R13/s0/metrics.json',
    'climb/runs/sp_nca_s0/metrics.json',
    'climb/runs/r34_imnet_x2/metrics.json',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, default=Path('reports/run_meta.json'))
    args = parser.parse_args()
    sources = {}
    for name in METRICS:
        data = json.loads((args.root/name).read_text())
        sources[name] = {key: data[key] for key in ('params', 'wall_s', 'wall', 'device', 'epochs') if key in data}
        if name == 'runs/R5/s0/metrics.json':
            sources[name]['config'] = {key: data['config'][key] for key in ('lr', 'weight_decay', 'batch_size')}
    name = 'conn/data/filter_stats.json'
    sources[name] = json.loads((args.root/name).read_text())
    doc = dict(producer='python -m scripts.snapshot_run_meta', sources=sources)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1)+'\n')


if __name__ == '__main__':
    main()
