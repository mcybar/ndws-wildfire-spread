import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import Warp, angle_schedule, wind_to_angle


def resolve_advection(config):
    if config.get('extra_channel') == 'advect' and config.get('advect_c') is None:
        with Path('runs/R2/s0/metrics.json').open() as f:
            c = json.load(f)['config']['c']
        config = dict(config,advect_c=float(c))
    return config


def model_inputs(warp, xb, theta, flip, config, wind_rng=None):
    config = resolve_advection(config)
    z = warp.inputs(xb, theta, flip)
    if config.get('wind_shuffle', False):
        if wind_rng is None:
            wind_rng = torch.Generator().manual_seed(30000)
        order = torch.randperm(len(z), generator=wind_rng).to(z.device)
        z[:,9:11] = z[order,9:11]
    extra = config.get('extra_channel', 'none')
    if extra == 'advect':
        steps = int(config.get('advect_steps', 5))
        angle = torch.as_tensor(wind_to_angle(xb.detach().cpu().numpy()), device=xb.device)
        distance = config['advect_c']*xb[:, 8].mean((1,2))
        offset = torch.linspace(0, 1, steps+1, device=xb.device)[None]*distance[:, None]
        yy, xx = torch.meshgrid(torch.arange(64, device=xb.device),
                                torch.arange(64, device=xb.device), indexing='ij')
        # backward sample upstream to spread the observed fire downwind
        gx = xx[None,None]-offset[:,:,None,None]*angle.sin()[:,None,None,None]
        gy = yy[None,None]+offset[:,:,None,None]*angle.cos()[:,None,None,None]
        grid = torch.stack((2*(gx+0.5)/64-1, 2*(gy+0.5)/64-1), -1)
        prev = (xb[:,11:12] == 1).float().repeat_interleave(steps+1, 0)
        adv = F.grid_sample(prev, grid.flatten(0,1), mode='nearest', align_corners=False)
        adv = adv.reshape(len(xb), steps+1, 64,64).amax(1).to(torch.int8)
        z[:,13] = (warp.labels(adv, theta, flip) == 1).float()
    if extra == 'absolute':
        angle = torch.as_tensor(wind_to_angle(xb.detach().cpu().numpy()), device=xb.device)
        sin = angle.sin()[:,None,None,None].expand(-1,1,z.shape[2],z.shape[3])
        cos = angle.cos()[:,None,None,None].expand_as(sin)
        z = torch.cat((z[:,:13], sin*z[:,12:13], cos*z[:,12:13]), 1)
    if config.get('wind_channels') == 'none':
        z = torch.cat((z[:,:9], z[:,11:]), 1)
    elif config.get('wind_channels') == 'speed':
        z = torch.cat((z[:,:9], z[:,9:11].square().sum(1,keepdim=True).sqrt(), z[:,11:]), 1)
    if config.get('drop_ndvi', False):
        z = torch.cat((z[:,:2], z[:,3:]), 1)
    return z


def input_channels(config):
    n = 15 if config.get('extra_channel') == 'absolute' else 14
    n -= {'none': 2, 'speed': 1}.get(config.get('wind_channels'), 0)
    return n-int(config.get('drop_ndvi', False))


@torch.no_grad()
def predict(model, x, config, device, batch_size=None, angles=None, seed=0):
    config = resolve_advection(config)
    model.eval()
    warp = Warp(canvas=config.get('canvas',96), device=device)
    batch_size = batch_size or config.get('batch_size',64)
    wind_rng = torch.Generator().manual_seed(seed+30000)
    out = np.empty((len(x),64,64), dtype=np.float32)
    theta = angle_schedule(config['angle_mode'], x, np.random.default_rng(0),
                           train=False, **config.get('angle_kwargs',{}))
    if angles is not None:
        theta = np.full(len(x),angles,dtype=np.float32)
    for start in range(0,len(x),batch_size):
        stop = start+batch_size
        xb = torch.as_tensor(x[start:stop].astype(np.float32), device=device)
        tb = torch.as_tensor(theta[start:stop], dtype=torch.float32, device=device)
        flip = torch.zeros(len(xb),dtype=torch.bool,device=device)
        z = model_inputs(warp, xb, tb, flip, config, wind_rng)
        p = model(z)[:,0].float().sigmoid()
        out[start:stop] = warp.unwarp(p,tb,flip).cpu().numpy()
    return out


def validation_metrics(p, y, prev):
    from src import metrics as m
    thr = float(m.f1_opt_threshold(p,y))
    values = m.threshold_metrics(p,y,thr)
    direction = m.dae_summary(m.dae(p,y,prev))
    return dict(ap_pooled=float(m.ap_pooled(p,y)), ap_new=float(m.ap_new(p,y,prev)[0]),
                f1_at_val_thr=float(values['f1']), thr=thr,
                precision=float(values['precision']), recall=float(values['recall']),
                iou=float(values['iou']), area_ratio=float(values['area_ratio']),
                ece=float(m.ece(p,y)), brier=float(m.brier(p,y)),
                dae_median_deg=float(direction['median_deg']),
                dae_within45=float(direction['within45']))


def load_inputs(split, limit=None, root=None):
    # npz members load lazily: inference never opens the label member
    root = Path(root or os.environ.get('NDWS_ROOT','.'))
    with np.load(root/'data'/f'ndws_{split}.npz') as f:
        x = f['x']
    return x[:limit] if limit else x


def predict_tta(model, x, config, device, k, seed=0):
    # each prediction is already inverse-warped into the original frame
    out = np.zeros((len(x),64,64),dtype=np.float32)
    for angle in np.arange(k)*2*np.pi/k:
        out += predict(model,x,config,device,angles=angle,seed=seed)/k
    return out


def score_checkpoint(checkpoint, split_npz, limit=None):
    from src.train import make_model
    from src.utils import get_device
    if 'test' in Path(split_npz).stem.lower():
        raise ValueError('test labels are sealed; use make_tables.py after TEST-UNSEAL')
    ckpt = torch.load(checkpoint,map_location='cpu',weights_only=False)
    config, device = ckpt['config'], get_device()
    model = make_model(config,ckpt['seed']).to(device)
    model.load_state_dict(ckpt['best_model'])
    with np.load(split_npz) as f:
        x,y = f['x'],f['y']
    if limit:
        x,y = x[:limit],y[:limit]
    p = predict(model,x,config,device,seed=ckpt['seed'])
    return p, validation_metrics(p,y,x[:,11])


def reuse_row(row, seed=0, k=4, root=None, output=None, source=None, limit=None):
    from src.train import make_model
    from src.utils import get_device, git_sha
    if limit is not None and output is None:
        raise ValueError('limited reuse checks require --output outside the research runs')
    root = Path(root or os.environ.get('NDWS_ROOT','.')).resolve()
    source = Path(source) if source else root/'runs'/'R6'/f's{seed}'
    ckpt = torch.load(source/'ckpt.pt',map_location='cpu',weights_only=False)
    if ckpt['config']['row'] != 'R6' or ckpt['seed'] != seed:
        raise ValueError('reuse rows require the matching R6 seed checkpoint')
    if limit is None and not (ckpt.get('complete') and ckpt.get('limit') is None
                              and ckpt['epoch']+1 >= ckpt['config']['epochs']):
        raise ValueError('full reuse requires a completed, unlimited R6 checkpoint')
    config = dict(ckpt['config'],row=row if row == 'R8' else f'R9_K{k}',
                  angle_mode='aligned' if row == 'R8' else 'none')
    if row == 'R9':
        config['tta_k'] = k
    device = get_device()
    model = make_model(config,seed).to(device)
    model.load_state_dict(ckpt['best_model'])
    dest = Path(output or root/'runs')/config['row']/f's{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    for split in ('val','test'):
        x = load_inputs(split,limit,root)
        p = (predict(model,x,config,device,seed=seed) if row == 'R8'
             else predict_tta(model,x,config,device,k,seed=seed))
        np.save(dest/f'probs_{split}.npy',p.astype(np.float16))
        if split == 'val':
            with np.load(root/'data'/'ndws_val.npz') as f:
                y = f['y'][:len(p)]
            values = validation_metrics(p,y,x[:,11])
    result = dict(row=config['row'],seed=seed,git_sha=git_sha(),device=str(device),
                  wall_s=time.monotonic()-started,epochs=ckpt['epoch']+1,
                  best_epoch=ckpt['best_epoch'],params=sum(p.numel() for p in model.parameters()),
                  config=config,val=values,curves=ckpt['curves'],order_probe=ckpt['order_probe'],
                  source_checkpoint=str((source/'ckpt.pt').resolve()),training=False,limit=limit)
    import yaml
    (dest/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    (dest/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    # preserve both source states; this row has no optimizer steps of its own
    torch.save(dict(ckpt,config=config,limit=limit,complete=limit is None,
                    source_checkpoint=result['source_checkpoint']),dest/'ckpt.pt')
    return result


def main():
    from src.train import make_model
    from src.utils import get_device
    parser = argparse.ArgumentParser()
    parser.add_argument('--run')
    parser.add_argument('--row',choices=('R8','R9'))
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--tta-k',type=int,choices=(4,8),default=4)
    parser.add_argument('--root',default=os.environ.get('NDWS_ROOT','.'))
    parser.add_argument('--output')
    parser.add_argument('--split', choices=('val','test'), default='val')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.row:
        print(json.dumps(reuse_row(args.row,args.seed,args.tta_k,args.root,args.output,args.run,args.limit)))
        return
    if not args.run:
        parser.error('--run or --row is required')
    run = Path(args.run)
    ckpt = torch.load(run/'ckpt.pt', map_location='cpu', weights_only=False)
    config = ckpt['config']
    device = get_device()
    model = make_model(config, ckpt['seed']).to(device)
    model.load_state_dict(ckpt['best_model'])
    x = load_inputs(args.split,args.limit,args.root)
    p = (predict_tta(model,x,config,device,config['tta_k'],seed=ckpt['seed']) if config.get('tta_k')
         else predict(model,x,config,device,seed=ckpt['seed']))
    np.save(run/f'probs_{args.split}.npy',p.astype(np.float16))
    if args.split == 'val':
        with np.load(Path(args.root)/'data'/'ndws_val.npz') as f:
            y = f['y'][:len(p)]
        print(json.dumps(validation_metrics(p,y,x[:,11])))


if __name__ == '__main__':
    main()
