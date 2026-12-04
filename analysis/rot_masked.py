"""original question without the sampling artefact: R5 (no rotation) / R6 (random rotation) / R7 (wind-aligned)
with the label's centre 5x5 around the sampled pixel (row 32, col 31) set to unknown in train AND val (selection +
reported AP). src/train.py untouched.
usage: python -m analysis.rot_masked <R5|R6|R7> <seed> -> climb/rotmask/<row>m/s<seed>
"""

def main():
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    import src.train as T

    row, seed = sys.argv[1], int(sys.argv[2])
    _load = T.load_split


    def load_split(split):
        x, y = _load(split)
        y = y.copy(); y[:,30:35,29:34] = -1
        return x, y


    T.load_split = load_split
    config = T.load_config(ROOT/f'configs/{row}.yaml')
    config['row'] = row+'m'
    T.run(config,seed,output=str(ROOT/'climb/rotmask'))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
