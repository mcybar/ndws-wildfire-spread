import argparse
import copy
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import yaml

from src.data import Warp, angle_schedule, load_split
from src.evaluate import input_channels, load_inputs, model_inputs, predict, resolve_advection, validation_metrics
from src.losses import masked_weighted_bce
from src.models import build_model
from src.utils import get_device, git_sha, set_seed


def load_config(path):
    path = Path(path)
    with (path.parent/'base.yaml').open() as f:
        config = yaml.safe_load(f)
    with path.open() as f:
        config.update(yaml.safe_load(f) or {})
    return config


def make_model(config, seed):
    # draw the shared backbone before resizing the ablation's input layer
    torch.manual_seed(seed)
    model = build_model(config.get('model','small_unet'),14,config.get('dropout',0))
    n = input_channels(config)
    if n != 14:
        name, old = next((name, module) for name,module in model.named_modules()
                         if isinstance(module,nn.Conv2d))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            new = nn.Conv2d(n,old.out_channels,old.kernel_size,old.stride,old.padding,
                            bias=old.bias is not None)
        parent, _, child = name.rpartition('.')
        setattr(model.get_submodule(parent),child,new)
    return model


def save_checkpoint(path, state):
    temp = path.with_suffix('.tmp')
    torch.save(state,temp)
    os.replace(temp,path)


def run(config, seed=0, resume=False, limit=None, output='runs',
        val_split='val', write_test=True, data_root=None, max_epochs=None):
    from src.metrics import ap_pooled
    if val_split not in ('val','val_search'):
        raise ValueError('training selection uses val or val_search only')
    if val_split == 'val_search':
        write_test = False
    set_seed(seed)
    device = get_device()
    device_type = torch.device(device).type
    amp = bool(config.get('amp',True) and device_type == 'cuda')
    model = make_model(config,seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config['lr'],
                                   weight_decay=config['weight_decay'])
    schedule = config.get('schedule','cosine')
    warmup = config.get('warmup_epochs',0)
    if schedule == 'onecycle':
        if data_root is None:
            n_train = len(load_split('train')[0])
        else:
            with np.load(Path(data_root)/'data'/'ndws_train.npz') as f:
                n_train = len(f['x'])
        n_train = min(n_train,limit) if limit else n_train
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,max_lr=config['lr'],epochs=config['epochs'],
            steps_per_epoch=(n_train+config['batch_size']-1)//config['batch_size'])
    elif schedule == 'constant_warmup' or warmup:
        import math
        def multiplier(epoch):
            if epoch < warmup:
                return (epoch+1)/warmup
            if schedule == 'constant_warmup':
                return 1.
            progress = (epoch-warmup)/max(config['epochs']-warmup,1)
            floor = config['min_lr']/config['lr']
            return floor+(1-floor)*(1+math.cos(math.pi*progress))/2
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,T_max=config['epochs'],eta_min=config['min_lr'])
    scaler = torch.amp.GradScaler('cuda',enabled=amp)
    order_rng = np.random.default_rng(seed)
    flip_rng = np.random.default_rng(seed+10000)
    angle_rng = np.random.default_rng(seed+20000)
    wind_rng = torch.Generator().manual_seed(seed+30000)
    run_dir = Path(output)/config['row']/f's{seed}'
    run_dir.mkdir(parents=True,exist_ok=True)
    ckpt_path = run_dir/'ckpt.pt'
    saved = torch.load(ckpt_path,map_location='cpu',weights_only=False) if resume and ckpt_path.exists() else None
    if saved is not None and config.get('extra_channel') == 'advect' and config.get('advect_c') is None:
        config = dict(config,advect_c=saved['config']['advect_c'])
    config = resolve_advection(config)
    start, best_ap, best_epoch, wall_s = 0, -float('inf'), -1, 0
    best_model = None
    curves = dict(epoch=[],train_loss=[],val_ap=[])
    order_probe = None
    if saved is not None:
        # continuing a different experiment under an old row would invalidate pairing
        old = {k:v for k,v in saved['config'].items() if k != 'epochs'}
        new = {k:v for k,v in config.items() if k != 'epochs'}
        if (old != new or saved['seed'] != seed or saved['limit'] != limit
                or saved.get('selection_split','val') != val_split):
            raise ValueError('resume config, seed, or limit differs from checkpoint')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scheduler.T_max = config['epochs']
        scaler.load_state_dict(saved['scaler'])
        start = saved['epoch']+1
        best_ap, best_epoch = saved['best_ap'], saved['best_epoch']
        best_model, curves, wall_s = saved['best_model'], saved['curves'], saved['wall_s']
        order_probe = saved.get('order_probe')
        order_rng.bit_generator.state = saved['order_rng']
        flip_rng.bit_generator.state = saved['flip_rng']
        angle_rng.bit_generator.state = saved['angle_rng']
        if 'wind_rng' in saved:
            wind_rng.set_state(saved['wind_rng'])
        torch.set_rng_state(saved['torch_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        if device_type == 'cuda':
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        if device_type == 'mps':
            torch.mps.set_rng_state(saved['mps_rng'])
    with (run_dir/'config.yaml').open('w') as f:
        yaml.safe_dump(config,f,sort_keys=False)
    if data_root is None:
        x, y = load_split('train')
        xv, yv = load_split(val_split)
    else:
        with np.load(Path(data_root)/'data'/'ndws_train.npz') as f:
            x,y = f['x'],f['y']
        with np.load(Path(data_root)/'data'/f'ndws_{val_split}.npz') as f:
            xv,yv = f['x'],f['y']
    if limit:
        x,y,xv,yv = x[:limit],y[:limit],xv[:limit],yv[:limit]
    if start > 0 and order_probe is None:
        # old checkpoints used these same independent epoch-1 generators
        order_probe = dict(first_idx=np.random.default_rng(seed).permutation(len(x))[:32].tolist(),
                           flip_sum=int((np.random.default_rng(seed+10000).random(len(x)) <
                                         (0.5 if config.get('flips',True) else 0)).sum()))
    warp = Warp(canvas=config['canvas'],device=device)
    started = time.monotonic()
    peak_vram = 0.
    for epoch in range(start,min(config['epochs'],max_epochs or config['epochs'])):
        model.train()
        order = order_rng.permutation(len(x))
        flips = flip_rng.random(len(x)) < (0.5 if config.get('flips',True) else 0)
        if epoch == 0:
            order_probe = dict(first_idx=order[:32].tolist(),flip_sum=int(flips.sum()))
        angles = angle_schedule(config['angle_mode'],x,angle_rng,train=True,
                                **config.get('angle_kwargs',{}))
        total_loss, n_observed = 0., 0
        for pos in range(0,len(x),config['batch_size']):
            idx = order[pos:pos+config['batch_size']]
            xb = torch.as_tensor(x[idx].astype(np.float32),device=device)
            yb = torch.as_tensor(y[idx],device=device)
            theta = torch.as_tensor(angles[idx],dtype=torch.float32,device=device)
            flip = torch.as_tensor(flips[idx],device=device)
            z = model_inputs(warp,xb,theta,flip,config,wind_rng)
            target = warp.labels(yb,theta,flip)
            # validity stays channel 12 in the original warp, before feature ablations
            valid = warp.labels(torch.ones_like(yb),theta,flip) == 1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device_type,enabled=amp):
                loss = masked_weighted_bce(model(z),target,valid,config['alpha'])
            if device_type == 'mps':
                peak_vram = max(peak_vram,torch.mps.driver_allocated_memory()/2**20)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if device_type == 'mps':
                peak_vram = max(peak_vram,torch.mps.driver_allocated_memory()/2**20)
            if schedule == 'onecycle':
                scheduler.step()
            n = int(((target != -1) & valid).sum())
            total_loss += float(loss.detach())*n
            n_observed += n
        p = predict(model,xv,config,device,seed=seed)
        val_ap = float(ap_pooled(p,yv))
        if best_model is None or val_ap > best_ap:
            best_ap, best_epoch = val_ap, epoch+1
            best_model = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        curves['epoch'].append(epoch+1)
        curves['train_loss'].append(total_loss/max(n_observed,1))
        curves['val_ap'].append(val_ap)
        if schedule != 'onecycle':
            scheduler.step()
        state = dict(
            config=copy.deepcopy(config),
            seed=seed,
            limit=limit,
            epoch=epoch,
            selection_split=val_split,
            model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            best_model=best_model,
            best_ap=best_ap,
            best_epoch=best_epoch,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            curves=curves,
            order_probe=order_probe,
            wall_s=wall_s + time.monotonic() - started,
            order_rng=order_rng.bit_generator.state,
            flip_rng=flip_rng.bit_generator.state,
            angle_rng=angle_rng.bit_generator.state,
            wind_rng=wind_rng.get_state(),
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if device_type == 'cuda' else None,
            mps_rng=torch.mps.get_rng_state() if device_type == 'mps' else None,
            complete=False,
        )
        save_checkpoint(ckpt_path,state)
        print(
            f"{config['row']} s{seed} epoch {epoch+1}: loss={curves['train_loss'][-1]:.6f} val_ap={val_ap:.6f}",
            flush=True,
        )
    model.load_state_dict(best_model)
    p = predict(model,xv,config,device,seed=seed)
    values = validation_metrics(p,yv,xv[:,11])
    np.save(run_dir/'probs_val.npy',p.astype(np.float16))
    if write_test:
        xt = load_inputs('test',limit,data_root)
        np.save(run_dir/'probs_test.npy',predict(model,xt,config,device,seed=seed).astype(np.float16))
    result = dict(row=config['row'],seed=seed,git_sha=git_sha(),device=str(device),data_root=data_root,
                  wall_s=wall_s+time.monotonic()-started,epochs=len(curves['epoch']),
                  best_epoch=best_epoch,params=sum(p.numel() for p in model.parameters()),
                  config=config,val=values,curves=curves,order_probe=order_probe,
                  peak_vram_mb=torch.cuda.max_memory_allocated()/2**20 if device_type=='cuda' else peak_vram)
    temp = run_dir/'metrics.tmp'
    temp.write_text(json.dumps(result,indent=2)+'\n')
    os.replace(temp,run_dir/'metrics.json')
    state = torch.load(ckpt_path,map_location='cpu',weights_only=False)
    state['complete'] = len(curves['epoch']) >= config['epochs']
    state['order_probe'] = order_probe
    state['wall_s'] = result['wall_s']
    save_checkpoint(ckpt_path,state)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--output',default='runs')
    parser.add_argument('--data-root')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config['epochs'] = args.epochs
    run(config,args.seed,args.resume,args.limit,args.output,data_root=args.data_root)


if __name__ == '__main__':
    main()
