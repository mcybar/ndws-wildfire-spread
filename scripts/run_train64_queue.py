"""Run native-64 training queues: python -m scripts.run_train64_queue QUEUE [WORKERS].

Each non-comment line is a run name, a tab, and a JSON configuration override.
Completed runs are skipped; logs and run data retain their original disk locations.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_job(job):
    name, overrides = job
    log = ROOT/'climb/logs'/f'{name}.log'
    with log.open('w') as stream:
        subprocess.run([sys.executable, '-m', 'src.train64', name, '--set', overrides],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    results = [line for line in log.read_text().splitlines() if line.startswith('RESULT')]
    print(results[0] if results else f'FAIL {name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('workers', type=int, nargs='?', default=3)
    args = parser.parse_args()
    jobs = []
    for line in args.queue.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, overrides = line.split('\t', 1)
        if not (ROOT/'climb/runs'/name/'metrics.json').exists():
            jobs.append((name, overrides))
    (ROOT/'climb/logs').mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run_job, jobs))


if __name__ == '__main__':
    main()
