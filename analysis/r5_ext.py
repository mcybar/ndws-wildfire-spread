"""run the original R5 recipe (src/train.py, untouched) with population blanked and optionally the deduped
extension appended to train. usage: python -m analysis.r5_ext <seed> [--ext]   -> climb/r5runs/<row>/s<seed>"""

def main():
    import sys
    from pathlib import Path
    import numpy as np
    ROOT = Path(__file__).resolve().parents[1]
    import src.train as T
    import src.evaluate as E

    seed, ext = int(sys.argv[1]), '--ext' in sys.argv
    _load, _inputs = T.load_split, E.model_inputs


    def load_split(split):
        x, y = _load(split)
        if split == 'train' and ext:
            d = np.load(ROOT/'data/ext/ext_clean.npz')
            new = ~d['same_tile_day']
            x, y = np.concatenate([x,d['x'][new]]), np.concatenate([y,d['y'][new]])
        return x, y


    def model_inputs(*a, **k):
        z = _inputs(*a, **k)
        z[:,8] = 0   # population (continuous slot 8): WorldPop in the extension, blank for both arms
        return z


    T.load_split, T.model_inputs, E.model_inputs = load_split, model_inputs, model_inputs
    config = T.load_config(ROOT/'configs/R5.yaml')
    config['row'] = 'R5npx' if ext else 'R5np'
    T.run(config,seed,output=str(ROOT/'climb/r5runs'))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
