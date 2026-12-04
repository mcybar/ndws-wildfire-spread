"""honest stacker: GBM fit on train OOF CNN probs (region-day blocked folds), scored on val.
val probs = mean of the 5 fold models. usage: python -m analysis.stack_oof [run prefix, default oof]"""

def main():
    import sys, os, json
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    from sklearn.ensemble import HistGradientBoostingClassifier
    from src.metrics import ap_pooled

    pre = sys.argv[1] if len(sys.argv) > 1 else 'oof'
    R = 'climb/runs'
    tr, va = np.load('data/ndws_train.npz'), np.load('data/ndws_val.npz')
    xt, yt, xv, yv = tr['x'], tr['y'], va['x'], va['y']
    pt = np.full(yt.shape,np.nan,np.float32)
    pv = []
    for k in range(5):
        i = np.load(f'{R}/{pre}{k}/oof_idx.npy')
        pt[i] = np.load(f'{R}/{pre}{k}/probs_oof.npy').astype(np.float32)
        pv.append(np.load(f'{R}/{pre}{k}/probs_val.npy').astype(np.float32))
    pv = np.mean(pv,0)
    assert not np.isnan(pt).any()
    h = json.load(open('data/splits/val_halves.json'))
    S, C = np.array(h['val_search']), np.array(h['val_confirm'])
    print('train OOF AP %.4f | val fold-ensemble AP %.4f (search %.4f confirm %.4f)' % (
        ap_pooled(pt,yt),ap_pooled(pv,yv),ap_pooled(pv[S],yv[S]),ap_pooled(pv[C],yv[C])))

    lg = lambda q: np.log(np.clip(q,1e-6,1))-np.log(np.clip(1-q,1e-6,1))
    def feats(x, p, names):
        n = len(x); x = x.astype(np.float32)
        prev = x[:,11] == 1
        dist = np.stack([distance_transform_edt(~t) if t.any() else np.full(t.shape,99.) for t in prev])
        tile = lambda v: np.broadcast_to(v[:,None,None],(n,64,64))
        near = dist <= 5
        f = dict(
            logit=lg(p),
            dist=np.minimum(dist, 40),
            prev=prev,
            unk=x[:, 11] == -1,
            t_sum=tile(np.log1p(p.sum((1, 2)))),
            t_max=tile(p.max((1, 2))),
            t_prev=tile(np.log1p(prev.sum((1, 2)))),
            t_near=tile((p * near).sum((1, 2)) / np.maximum(near.sum((1, 2)), 1)),
            elev=x[:, 0],
            pdsi=x[:, 1],
            ndvi=x[:, 2],
            pr=x[:, 3],
            sph=x[:, 4],
            tmmn=x[:, 6],
            tmmx=x[:, 7],
            vs=x[:, 8],
            erc=x[:, 9],
            pop=x[:, 10],
            t_vs=tile(x[:, 8].mean((1, 2))),
            t_erc=tile(x[:, 9].mean((1, 2))),
        )
        return np.stack([np.asarray(f[k],np.float32) for k in names],-1).reshape(-1,len(names))

    sets = dict(
        calib='logit,dist,prev,unk,t_sum,t_max,t_prev,t_near',
        all='logit,dist,prev,unk,t_sum,t_max,t_prev,t_near,elev,pdsi,ndvi,pr,sph,tmmn,tmmx,vs,erc,pop,t_vs,t_erc',
    )
    for tag in os.environ.get('SETS','calib,all').split(','):
        names = sets[tag].split(',')
        F, t = feats(xt,pt,names), yt.reshape(-1)
        keep = (t != -1) & ((t == 1) | (np.random.default_rng(0).random(len(t)) < 0.1))
        g = HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=500,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=0,
        )
        g.fit(F[keep],t[keep])
        q = g.predict_proba(feats(xv,pv,names))[:,1].reshape(yv.shape)
        np.save(f'{R}/stack_{pre}_{tag}_val.npy',q.astype(np.float16))
        print('%-6s stack val AP %.4f (search %.4f confirm %.4f) iters %d' % (
            tag,ap_pooled(q,yv),ap_pooled(q[S],yv[S]),ap_pooled(q[C],yv[C]),g.n_iter_))


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
