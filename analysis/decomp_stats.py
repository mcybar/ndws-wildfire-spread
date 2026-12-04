"""Exploratory dataset decomposition for paper audit statistics."""

def main():
    import sys, glob, numpy as np
    from src.metrics import ap_pooled

    for split in ('train','val'):
        d = np.load(f'data/ndws_{split}.npz'); x, y = d['x'], d['y']
        prev = x[:,11]; obs = y != -1
        pos = (y == 1) & obs
        print(split, 'pos rate %.4f' % (pos.sum()/obs.sum()))
        print(' pos that were burning at t: %.3f' % ((pos & (prev == 1)).sum()/pos.sum()))
        print(' pos with prev unknown: %.3f' % ((pos & (prev == -1)).sum()/pos.sum()))
        print(' P(y=1|prev=1)=%.3f  P(y=1|prev=0)=%.5f' % ((pos & (prev==1)).sum()/(obs & (prev==1)).sum(),
                                                           (pos & (prev==0)).sum()/(obs & (prev==0)).sum()))
        t_has_prev = (prev == 1).any((1,2)); t_has_y = pos.any((1,2))
        print(
            ' tiles: prev fire %.3f, next fire %.3f, next fire w/o prev %.3f'
            % (t_has_prev.mean(), t_has_y.mean(), (t_has_y & ~t_has_prev).mean())
        )
        print(' tiles with any -1 label: %.3f, unknown label frac %.4f' % ((y==-1).any((1,2)).mean(), (~obs).mean()))
        if split == 'val':
            P = np.mean([np.load(f).astype(np.float32) for f in glob.glob('runs/R5/s*/probs_val.npy')],0)
            for name, m in [('all', obs), ('prev=1', obs & (prev==1)), ('prev=0', obs & (prev==0))]:
                print(' R5ens AP on %s: %.4f (n_pos %d)' % (name, ap_pooled(P[m], y[m]), (y[m]==1).sum()))
            # oracle: perfect on one subset, model on the other -> how much each subtask is worth
            for name, m in [('prev=1', prev==1), ('prev=0', prev==0)]:
                Q = P.copy(); Q[m & (y==1)] = 1.0; Q[m & (y==0)] = 0.0
                print(' oracle on %s -> pooled AP %.4f' % (name, ap_pooled(Q,y)))
            # tile-level oracle: rescale each tile by the true next-day count
            cnt = pos.sum((1,2)).astype(np.float32)
            Q = P*(cnt[:,None,None] > 0)
            print(' oracle tile "any fire tomorrow" gate -> %.4f' % ap_pooled(Q,y))
            Q = P/ (P.sum((1,2),keepdims=True)+1e-6) * cnt[:,None,None]
            print(' oracle tile area rescale -> %.4f' % ap_pooled(Q,y))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
