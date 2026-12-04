"""why does full-tile bandhv beat crop-trained A on the same 48x48 windows? 2x2: model (A crop-trained,
bandhv full-tile) x input (48 window, full 64 tile then cut). val_confirm band AP on the window targets, seeds 1-3.
bandhv gains from full input but A doesn't -> position use; both gain alike -> context outside the window."""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np, torch
    ROOT = Path(__file__).resolve().parents[1]
    from src.train64 import build, predict, features, to_phys, get_device
    from src import spread as SP
    from src.metrics import ap_pooled

    R = ROOT/'climb/runs'
    z = np.load(ROOT/'data/ndws_val.npz'); x, y = z['x'], z['y']
    off = np.load(R/'cr_A_s1/crop_off.npy'); c = 48
    r = np.arange(c); n = np.arange(len(y))[:,None,None]
    rows, cols = off[:,0,None,None]+r[:,None], off[:,1,None,None]+r[None]
    yc = y.copy(); yc[:,30:35,29:34] = -1
    prev = x[:,11][n,rows,cols]
    t = SP.target(yc[n,rows,cols],prev,SP.geometry(prev),km=5)
    C = np.array(json.load(open(ROOT/'data/splits/val_halves.json'))['val_confirm'])
    d = get_device()
    Xfull = torch.as_tensor(x).to(d)
    Xwin = torch.as_tensor(np.ascontiguousarray(x.transpose(0,2,3,1)[n,rows,cols].transpose(0,3,1,2))).to(d)


    def maps(name):
        cfg = json.load(open(R/name/'metrics.json'))['cfg']
        m = build(cfg,features(to_phys(Xfull[:2]),cfg['feats']).shape[1]).to(d)
        m.load_state_dict(torch.load(R/name/'model.pt',map_location=d))
        return predict(m,Xwin,cfg), predict(m,Xfull,cfg)[n,rows,cols]   # best checkpoint only, hv TTA


    res = {}
    for tag, pat in (('A_crop_trained','cr_A_s{}'),('bandhv_full_trained','sp2_bandhv_s{}')):
        w, f = zip(*[maps(pat.format(s)) for s in (1,2,3)])
        res[tag] = dict(window_input=[round(ap_pooled(p[C],t[C]),4) for p in w],
                        full_input=[round(ap_pooled(p[C],t[C]),4) for p in f])
        res[tag]['mean_gain_full_minus_window'] = round(
            float(np.mean(np.subtract(res[tag]['full_input'], res[tag]['window_input']))), 4
        )
    print(json.dumps(res,indent=1))
    json.dump(res,open(ROOT/'analysis/context_probe.json','w'),indent=1)


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
