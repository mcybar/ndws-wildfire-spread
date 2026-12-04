"""how many extension tiles are exact copies of NDWS val/test tile-days? (inputs only: zero-shift elevation match
with identical PrevFireMask and tmmx). training on the raw extension would then train on NDWS val/test labels."""

def main():
    import sys
    from pathlib import Path
    import numpy as np
    from analysis.dedup import Index

    D = Path(__file__).resolve().parents[1]/'data'
    x = np.concatenate([np.load(D/f'ext/ext_{s}.npz')['x'] for s in ('train','val','test')])
    for s in ('train','val','test'):
        nx = np.load(D/f'ndws_{s}.npz')['x']   # npz members load lazily: y is never read
        hit, partner = Index(nx[:,0]).overlaps(x[:,0])
        copies = set()
        for a, ps in enumerate(partner):
            for t, dr, dc in ps:
                if dr == 0 and dc == 0 and np.array_equal(x[a,11],nx[t,11]) and np.allclose(x[a,7],nx[t,7],atol=0.5):
                    copies.add(t)
        print(f'NDWS {s}: {len(copies)}/{len(nx)} tile-days reappear verbatim in the extension; '
              f'{hit.sum()} extension tiles overlap NDWS {s} locations')


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
