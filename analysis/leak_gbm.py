"""fire-blind probe: GBM on pixel covariates WITHOUT any fire channel, fit on train, scored on val.
physics cannot localise tomorrow's fire pixels from weather+terrain alone; high AP => cross-split location memorisation.
"""

def main():
    import sys, os
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from src.metrics import ap_pooled

    CH = dict(elev=0,pdsi=1,sph=4,tmmx=7,vs=8,erc=9)
    use = os.environ.get('FEATS','elev,pdsi,sph,tmmx,vs,erc').split(',')
    tr, va = np.load('data/ndws_train.npz'), np.load('data/ndws_val.npz')
    def rows(x, y, neg=None, seed=0):
        f = np.stack([x[:,CH[k]].astype(np.float32) for k in use],-1).reshape(-1,len(use))
        t = y.reshape(-1); keep = t != -1
        if neg: keep &= (t == 1) | (np.random.default_rng(seed).random(len(t)) < neg)
        return f[keep], t[keep]
    f, t = rows(tr['x'],tr['y'],neg=0.05)
    print(use, 'fit rows', len(t))
    g = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=100, random_state=0
    ).fit(f, t)
    xv, yv = va['x'], va['y']
    fv = np.stack([xv[:,CH[k]].astype(np.float32) for k in use],-1).reshape(-1,len(use))
    p = g.predict_proba(fv)[:,1].reshape(yv.shape)
    print('val AP fire-blind GBM: %.4f (pos rate %.4f)' % (ap_pooled(p,yv),(yv==1).sum()/(yv!=-1).sum()))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
