"""Do adjacent-day training masks reveal validation labels at identical locations?
Match locations by exact elevation hash only.
"""

def main():
    import sys, hashlib, glob
    import numpy as np
    from src.metrics import ap_pooled

    tr, va = np.load('data/ndws_train.npz'), np.load('data/ndws_val.npz')
    xt, yt, xv, yv = tr['x'], tr['y'], va['x'], va['y']
    h = lambda e: hashlib.blake2b(np.round(e).astype(np.int16).tobytes(),digest_size=8).hexdigest()
    idx = {}
    for i, e in enumerate(xt[:,0]):
        if e.std() > 1: idx.setdefault(h(e),[]).append(i)
    match = [idx.get(h(e),[]) if e.std() > 1 else [] for e in xv[:,0]]
    has = np.array([len(m) > 0 for m in match])
    print('val tiles with exact-location train twin: %d / %d' % (has.sum(),len(xv)))
    # leak score: union of twins' PrevFireMask and FireMask
    L = np.zeros(yv.shape,np.float32)
    for i, m in enumerate(match):
        if m:
            L[i] = np.maximum((xt[m,11] == 1).max(0),(yt[m] == 1).max(0))
    P = np.mean([np.load(f).astype(np.float32) for f in glob.glob('runs/R5/s*/probs_val.npy')],0)
    H = np.nonzero(has)[0]
    print('on twin tiles: model AP %.4f, leak-mask AP %.4f, model+leak %.4f' % (
        ap_pooled(P[H],yv[H]), ap_pooled(L[H],yv[H]), ap_pooled(P[H]+L[H],yv[H])))
    print('full val: model %.4f, model+leak %.4f' % (ap_pooled(P,yv),ap_pooled(P+L,yv)))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
