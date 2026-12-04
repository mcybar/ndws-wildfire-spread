"""does full-tile bandhv use absolute position? shift each full val tile by (dy,dx) (edge-replicate pad), predict,
shift the map back, score val_confirm band AP on the same 48x48 windows as context_probe. context is (almost) kept,
the centre moves. a drop for small shifts = position use. seeds 1-3.
usage: python -m analysis.shift_probe [out.json run ...]  (no args = the original bandhv / cr_A read)"""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np, torch, torch.nn.functional as F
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
    pad = F.pad(torch.as_tensor(x).float(),(8,8,8,8),mode='replicate')

    res = {}
    out = sys.argv[1] if len(sys.argv) > 1 else 'shift_probe.json'
    names = sys.argv[2:] or ['sp2_bandhv_s1','sp2_bandhv_s2','sp2_bandhv_s3','cr_A_s1','cr_A_s2','cr_A_s3']
    for name in names:
        cfg = json.load(open(R/name/'metrics.json'))['cfg']
        m = build(cfg,features(to_phys(pad[:2,:,8:72,8:72].to(d)),cfg['feats']).shape[1]).to(d)
        m.load_state_dict(torch.load(R/name/'model.pt',map_location=d))
        row = {}
        for dy, dx in ((0,0),(4,0),(0,4),(8,0),(0,8),(-8,-8)):
            p = predict(m,pad[:,:,8-dy:72-dy,8-dx:72-dx].to(d),cfg)
            p = np.pad(p,((0,0),(8,8),(8,8)),mode='edge')[:,8+dy:72+dy,8+dx:72+dx]   # back to the tile frame
            row[f'{dy},{dx}'] = round(ap_pooled(p[n,rows,cols][C],t[C]),4)
        res[name] = row; print(name,row,flush=True)
    json.dump(res,open(ROOT/'climb'/out,'w'),indent=1)


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
