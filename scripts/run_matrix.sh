#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# queue lines: config path, seed; blank lines and # comments are ignored
exec "${NDWS_PYTHON:-.venv/bin/python}" - "$@" <<'PY'
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import torch

from src.evaluate import resolve_advection
from src.train import load_config

parser = argparse.ArgumentParser(description='parallel training queue; resumes incomplete checkpoints')
parser.add_argument('queue')
parser.add_argument('--workers',type=int,default=1)
parser.add_argument('--dry-run',action='store_true')
parser.add_argument('--limit',type=int)
parser.add_argument('--epochs',type=int)
parser.add_argument('--output')
parser.add_argument('--data-root')
args = parser.parse_args()
if args.workers < 1:
    parser.error('--workers must be positive')
if args.limit is not None and args.output is None:
    parser.error('--limit requires --output outside the research runs')
output = Path(args.output or 'runs').resolve()
if args.limit is not None and output.is_relative_to(Path('runs').resolve()):
    parser.error('limited checks cannot write research runs')
output.mkdir(parents=True,exist_ok=True)
jobs = [shlex.split(line,comments=True) for line in Path(args.queue).read_text().splitlines()]
jobs = [fields for fields in jobs if fields]


def train(fields):
    config_path, seed = fields
    seed = int(seed)
    if config_path in ('R1', 'R2', 'R3'):
        cmd = [sys.executable, '-m', 'src.baselines', '--rows', config_path, '--seed', str(seed)]
        if args.output is not None:
            cmd += ['--output', str(output)]
        if args.data_root is not None:
            cmd += ['--data-root', args.data_root]
        if args.limit is not None:
            cmd += ['--limit', str(args.limit)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
        return 1
    config = load_config(config_path)
    if args.epochs is not None:
        config['epochs'] = args.epochs
    run = output/config['row']/f's{seed}'
    run.mkdir(parents=True,exist_ok=True)
    # keep the file: unlinking a held flock would allow two owners
    with (run/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'busy {run}',flush=True)
            return 0
        ckpt = run/'ckpt.pt'
        done = False
        if ckpt.exists():
            saved = torch.load(ckpt,map_location='cpu',weights_only=False)
            config = resolve_advection(config)
            same = saved['config']==config and saved['seed']==seed and saved['limit']==args.limit
            if not same:
                raise ValueError(f'{run}: checkpoint belongs to a different config or smoke run')
            artifacts = ('metrics.json','probs_val.npy','probs_test.npy','config.yaml')
            done = saved.get('complete',False) and saved['epoch']+1 >= config['epochs']
            done = done and all((run/name).exists() for name in artifacts)
            if done:
                metrics = json.loads((run/'metrics.json').read_text())
                done = metrics['config']==config and metrics['epochs'] >= config['epochs']
        if done:
            print(f'skip {run}',flush=True)
            return 0
        cmd = [sys.executable,'-m','src.train','--config',config_path,'--seed',str(seed)]
        if args.output is not None:
            cmd += ['--output',str(output)]
        if args.limit is not None:
            cmd += ['--limit',str(args.limit)]
        if args.epochs is not None:
            cmd += ['--epochs',str(args.epochs)]
        if args.data_root is not None:
            cmd += ['--data-root',args.data_root]
        if ckpt.exists():
            cmd.append('--resume')
        print(shlex.join(cmd),flush=True)
        if not args.dry_run:
            subprocess.run(cmd,check=True,pass_fds=(lock.fileno(),matrix_lock.fileno()))
        return 1


started = time.monotonic()
matrix_path = Path('runs/.matrix.lock')
matrix_path.parent.mkdir(parents=True,exist_ok=True)
# shared across queues; children keep it held if the runner exits early
with matrix_path.open('a') as matrix_lock:
    fcntl.flock(matrix_lock,fcntl.LOCK_SH | fcntl.LOCK_NB)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = sum(pool.map(train,jobs))
print(json.dumps(dict(workers=args.workers,runs=completed,wall_s=time.monotonic()-started,
                      dry_run=args.dry_run)),flush=True)
PY
