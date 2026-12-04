"""mNDWS pretraining read: ft_mndws_s{k} vs cr25_A_s{k} (paired, same recipe, only init differs), plus the
pretrained-only (zero-shot) score. val_confirm band AP on the fixed 48x48 windows (crop25_read setup)."""

def main():
    import json, sys
    from pathlib import Path
    import numpy as np
    from analysis import crop25_read
    from types import SimpleNamespace
    CR = SimpleNamespace(**crop25_read.main())

    load = lambda nm: np.load(CR.R/nm/'probs_val.npy').astype(np.float32)
    ap = lambda p: CR.ap_pooled(p[CR.C],CR.t[CR.C])
    res = {}
    for k in (1,2,3):
        res[k] = dict(
            ctl=round(ap(load(f'cr25_A_s{k}')), 4),
            ft=round(ap(load(f'ft_mndws_s{k}')), 4),
            pre_only=round(ap(load(f'pre_mndws_s{k}')), 4),
        )
        res[k]['delta'] = round(res[k]['ft']-res[k]['ctl'],4)
    d = [r['delta'] for r in res.values()]
    res['rule'] = dict(
        mean_delta=round(float(np.mean(d)), 4), n_ge_008=sum(v >= 0.008 for v in d), n_ge_012=sum(v >= 0.012 for v in d)
    )
    res['rule']['adopt'] = bool(res['rule']['n_ge_008'] == 3 or res['rule']['n_ge_012'] >= 2)
    res['ens'] = dict(
        ctl=CR.ev(np.mean([load(f'cr25_A_s{k}') for k in (1, 2, 3)], 0)),
        ft=CR.ev(np.mean([load(f'ft_mndws_s{k}') for k in (1, 2, 3)], 0)),
    )
    print(json.dumps(res,indent=1))
    json.dump(res,open(CR.ROOT/'analysis/ft_read.json','w'),indent=1)


if __name__ == '__main__':
    import argparse
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        argparse.ArgumentParser(description=__doc__).print_help()
    else:
        main()
