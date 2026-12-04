"""Native-tile trainer: native 64x64, data resident on device, feature/aug/model/loss knobs.
select epochs on val_search, report val_confirm + full val. never touches test labels."""
import argparse, json, time, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
from src.constants import DATA_STATS, INPUT_FEATURES
from src.metrics import ap_pooled
from src.models import SmallUNet, ConvBlock
from src import spread as SP
from src.p6 import cut, windows
from src.utils import get_device

# raw order: elevation pdsi NDVI pr sph th tmmn tmmx vs erc population PrevFireMask
SCAL = [0,1,2,3,4,6,7,9,10]


def to_phys(x):
    # raw -> 12 channels with wind as (u,v) TO-components so flips/rot90 are just sign/swap ops
    x = x.float()
    lo = torch.tensor([DATA_STATS[INPUT_FEATURES[i]][0] for i in SCAL],device=x.device)[None,:,None,None]
    hi = torch.tensor([DATA_STATS[INPUT_FEATURES[i]][1] for i in SCAL],device=x.device)[None,:,None,None]
    s = x[:,SCAL].clamp(lo,hi)
    a = torch.deg2rad(x[:,5]+180)
    sp = x[:,8].clamp(0,10)
    u, v = sp*a.sin(), sp*a.cos()
    # ch 12/13 = orientation flags (+1 north-up / east-right), negated by flips; used only with feats 'flag'
    one = torch.ones_like(x[:,11:12])
    return torch.cat((s,u[:,None],v[:,None],x[:,11:12],one,one),1)   # 9 scalars, u, v, prev, flags


def augment(p, y, g, mode):
    # p (B,12,H,W) phys, y (B,H,W). row 0 = north, col 0 = west
    B = len(p)
    if mode == 'none':
        return p, y
    p = p.clone()
    y = y.clone()
    if mode != 'v':
        hf = torch.rand(B,generator=g) < 0.5
        if hf.any():
            i = hf.nonzero()[:,0].to(p.device)
            q = p[i].flip(-1)
            q[:,9] = -q[:,9]
            q[:,13] = -q[:,13]
            p[i] = q
            y[i] = y[i].flip(-1)
    if mode in ('hv','d4','v'):
        vf = torch.rand(B,generator=g) < 0.5
        if vf.any():
            i = vf.nonzero()[:,0].to(p.device)
            q = p[i].flip(-2)
            q[:,10] = -q[:,10]
            q[:,12] = -q[:,12]
            p[i] = q
            y[i] = y[i].flip(-2)
    if mode == 'd4':
        k = torch.randint(0,4,(B,),generator=g)
        for kk in (1,2,3):
            i = (k == kk).nonzero()[:,0].to(p.device)
            if len(i) == 0:
                continue
            q = torch.rot90(p[i],kk,(-2,-1))
            u, v = q[:,9].clone(), q[:,10].clone()
            for _ in range(kk):   # ccw image turn => vector (u,v)->(-v,u)
                u, v = -v, u
            q[:,9], q[:,10] = u, v
            p[i] = q
            y[i] = torch.rot90(y[i],kk,(-2,-1))
    return p, y


def features(p, feats):
    st = torch.tensor([DATA_STATS[INPUT_FEATURES[i]][2:] for i in SCAL],device=p.device)
    z = [(p[:,:9]-st[:,0][None,:,None,None])/st[:,1][None,:,None,None], p[:,9:11]/4]
    if 'log' in feats:
        # precip and population are heavy-tailed: log1p then rough rescale
        z[0] = z[0].clone()
        z[0][:,3] = torch.log1p(p[:,3])-0.5
        z[0][:,8] = torch.log1p(p[:,8])/2-1
    if 'nopop' in feats:
        # extension population is WorldPop 100 m, a different scale from NDWS: blank it everywhere
        z[0] = z[0].clone()
        z[0][:,8] = 0
    prev = (p[:,11:12] == 1).float()
    z.append(prev)
    if 'unk' in feats:
        z.append((p[:,11:12] == -1).float())
    if 'slope' in feats:
        e = F.pad(p[:,0:1],(1,1,1,1),mode='replicate')
        gx = (e[...,1:-1,2:]-e[...,1:-1,:-2])/2000   # east gradient, m per m
        gy = (e[...,:-2,1:-1]-e[...,2:,1:-1])/2000   # north gradient (row0 north)
        z += [gx*10, gy*10, (gx.square()+gy.square()).sqrt()*10]
        if 'upslope' in feats:
            z.append(p[:,9:10]*gx+p[:,10:11]*gy)   # wind . grad(elev): up to ~4
    if 'dil' in feats:
        for k in (3,7,15,31):
            z.append(F.max_pool2d(prev,k,1,k//2))
        z.append(prev-(-F.max_pool2d(-prev,3,1,1)))   # perimeter
    if 'vpd' in feats:
        T = p[:,6:7]-273.15   # tmmx; phys order: elev pdsi ndvi pr sph tmmn tmmx erc pop u v prev
        es = 0.6108*torch.exp(17.27*T/(T+237.3))
        P = 101.3*((293-0.0065*p[:,0:1])/293)**5.26
        q = p[:,4:5]
        ea = q*P/(0.622+0.378*q)
        z.append(((es-ea).clamp(min=0)-1.5)/1.0)
        # hot-dry-windy-ish
        sp = (p[:,9:10].square()+p[:,10:11].square()).sqrt()
        z.append(((es-ea).clamp(min=0)*sp-6)/5)
    if 'tile' in feats:
        frac = prev.mean((2,3),keepdim=True).expand_as(prev)
        z.append(frac.sqrt()*3)
        mu = p[:,9:11].mean((2,3),keepdim=True).expand(-1,-1,*prev.shape[2:])
        z.append(mu/4)
    if 'flag' in feats:
        # tells the net whether this sample was mirrored, so it can keep using absolute orientation
        z.append(p[:,12:14])
    if 'coord' in feats:
        H = prev.shape[-1]
        r = torch.linspace(-1,1,H,device=p.device)
        yy, xx = torch.meshgrid(r,r,indexing='ij')
        c = torch.stack((xx,yy,(xx.square()+yy.square()).sqrt()))[None].expand(len(p),-1,-1,-1)
        z.append(c)
    if 'geo' in feats:
        # distance to today's fire (ceil EDT, clipped at 10), outward normal, upslope and wind along it
        r = torch.arange(-10,11,device=p.device)
        rr = r[:,None]**2+r[None]**2
        dd = torch.zeros_like(prev)
        for k in range(1,11):
            dd = dd+1-(F.conv2d(prev,(rr <= k*k).float()[None,None],padding=10) > 0).float()
        e = F.pad(dd,(1,1,1,1),mode='replicate')
        nx = e[...,1:-1,2:]-e[...,1:-1,:-2]
        ny = e[...,:-2,1:-1]-e[...,2:,1:-1]   # east, north
        nn_ = (nx.square()+ny.square()).sqrt().clamp(min=1e-3)
        nx, ny = nx/nn_, ny/nn_
        el = F.pad(p[:,0:1],(1,1,1,1),mode='replicate')
        gx = (el[...,1:-1,2:]-el[...,1:-1,:-2])/2000
        gy = (el[...,:-2,1:-1]-el[...,2:,1:-1])/2000
        z += [dd/5-1, nx, ny, (gx*nx+gy*ny)*10, (p[:,9:10]*nx+p[:,10:11]*ny)/4]
    return torch.cat(z,1)


class NCA(nn.Module):
    # local spread: weight-tied 3x3 update unrolled K steps from today's fire, per-cell params from a shallow encoder
    def __init__(self, in_ch, hid=24, K=8, enc_w=32, mid=48, trunk=None):
        super().__init__()
        self.trunk = trunk
        self.enc = None if trunk is not None else nn.Sequential(ConvBlock(in_ch,enc_w),ConvBlock(enc_w,enc_w))
        self.upd = nn.Sequential(nn.Conv2d(hid+enc_w,mid,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(mid,hid,1))
        nn.init.zeros_(self.upd[-1].weight)
        nn.init.zeros_(self.upd[-1].bias)   # start as identity dynamics
        self.head = nn.Conv2d(hid,1,1)
        self.K, self.hid = K, hid

    def forward(self, x):
        theta = self.trunk(x) if self.trunk is not None else self.enc(x)
        s = torch.cat((x[:,11:12],torch.zeros(x.shape[0],self.hid-1,*x.shape[2:],device=x.device)),1)
        for _ in range(self.K):
            s = s+self.upd(torch.cat((s,theta),1))
        return self.head(s)


def band_mask(p, y, km):
    # observed cells within km px (euclidean) of today's fire and not burning today; one disc conv
    prev = (p[:,11:12] == 1).float()
    r = torch.arange(-km,km+1,device=p.device)
    disc = ((r[:,None]**2+r[None]**2) <= km*km).float()[None,None]
    return (F.conv2d(prev,disc,padding=km)[:,0] > 0) & (p[:,11] != 1) & (y != -1)


def crop(p, y, c, g):
    # random c x c window per tile, so the net can't read absolute position (reducing centre-position bias)
    B, H = len(p), p.shape[-1]
    o = torch.randint(0,H-c+1,(B,2),generator=g).to(p.device)
    r = torch.arange(c,device=p.device)
    b = torch.arange(B,device=p.device)[:,None,None]
    rows, cols = (o[:,0,None]+r)[:,:,None], (o[:,1,None]+r)[:,None,:]
    return p.permute(0,2,3,1)[b,rows,cols].permute(0,3,1,2), y[b,rows,cols]


HP, VP = (8-torch.arange(8))%8, (4-torch.arange(8))%8   # sector index under h / v mirror (bearing -b, pi-b)


def sector_target(p, y):
    # any new band cell in sector k; ch 14 = sector of the nearest fire px (full-tile geometry, pre-aug frame)
    s = p[:,14].long()
    s = torch.where(p[:,13] < 0,HP.to(s.device)[s],s)
    s = torch.where(p[:,12] < 0,VP.to(s.device)[s],s)
    new = ((y == 1) & band_mask(p,y,5)).float()
    return (F.one_hot(s,8)*new[...,None]).amax((1,2))


class WideUNet(nn.Module):
    def __init__(self, in_ch, w=32, depth=4, dropout=0, aux=False, norm='bn'):
        super().__init__()
        ch = [w*2**i for i in range(depth)]
        self.enc = nn.ModuleList([ConvBlock(in_ch if i == 0 else ch[i-1], ch[i], norm=norm) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i],ch[i-1],2,stride=2) for i in range(depth-1,0,-1)])
        self.dec = nn.ModuleList([ConvBlock(2*ch[i-1],ch[i-1],dropout,norm) for i in range(depth-1,0,-1)])
        # aux: ch1 = persist head (prev=1 px), ch2 = ignition head (prev=0 px), + tile log-count from bottleneck
        self.head = nn.Conv2d(w,3 if aux else 1,1)
        self.count = nn.Linear(ch[-1],1) if aux else None

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x,2))
            skips.append(x)
        if self.count is not None:
            self.count_pred = self.count(x.mean((2,3)))[:,0]
        for up, d, s in zip(self.ups, self.dec, skips[-2::-1]):
            x = d(torch.cat((up(x),s),1))
        return self.head(x)


class Up(nn.Module):
    # pretrained encoders downsample 32x; upsample 64->scale*64 then pool logits back
    def __init__(self, net, scale):
        super().__init__()
        self.net, self.scale = net, scale
    def forward(self, x):
        if self.scale == 1:
            return self.net(x)
        x = F.interpolate(x,scale_factor=self.scale,mode='bilinear',align_corners=False)
        return F.avg_pool2d(self.net(x),self.scale)


def build(cfg, in_ch):
    m = cfg['model']
    if m == 'small':
        net = SmallUNet(in_ch,cfg.get('dropout',0),cfg.get('pad','zeros'))
        if cfg.get('sector_aux'):
            # 8 sigmoid outputs off the pooled bottleneck: does fire advance in sector k
            net.sec = nn.Linear(256,8)
            net.enc4.register_forward_hook(lambda m_,i,o: setattr(net,'sec_logit',net.sec(o.mean((2,3)))))
        return net
    if m == 'nca':
        return NCA(in_ch,cfg.get('hid',24),cfg.get('K',8))
    if m == 'ncahyb':
        trunk = SmallUNet(in_ch,cfg.get('dropout',0))
        trunk.head = nn.Conv2d(32,32,1)
        return NCA(in_ch,cfg.get('hid',24),cfg.get('K',4),trunk=trunk)
    if m == 'wide':
        return WideUNet(
            in_ch,
            cfg.get('width', 48),
            cfg.get('depth', 4),
            cfg.get('dropout', 0),
            bool(cfg.get('aux')),
            cfg.get('norm', 'bn'),
        )
    import segmentation_models_pytorch as smp
    arch = getattr(smp, cfg.get('arch','Unet'))
    net = arch(encoder_name=m,encoder_weights=cfg.get('weights'),in_channels=in_ch,classes=1)
    return Up(net,cfg.get('scale',1))


def loss_fn(logit, y, cfg, p=None):
    if cfg.get('target'):
        y = torch.where(band_mask(p,y,10 if cfg['target'] == 'band10' else 5),y,-1)
    keep = y != -1
    t = (y == 1).float()
    a = cfg.get('alpha',1.)
    w = torch.where(t > 0, a, 1.)*keep
    if cfg.get('band_w') is not None:
        w = w*torch.where(band_mask(p,y,5),1.,cfg['band_w'])
    bce = F.binary_cross_entropy_with_logits(logit,t,reduction='none')
    if cfg.get('focal',0):
        pt = torch.exp(-bce)
        bce = bce*(1-pt)**cfg['focal']
    loss = (bce*w).sum()/keep.sum().clamp(min=1)
    if cfg.get('dice',0):
        pr = logit.sigmoid()*keep
        inter = (pr*t).sum()
        den = pr.sum()+(t*keep).sum()
        loss = loss+cfg['dice']*(1-(2*inter+1)/(den+1))
    return loss


def aux_loss(model, out, y, prev, cfg):
    # masked sub-task heads + tile count regression, weights cfg['aux']
    w = cfg['aux']
    keep = y != -1
    t = (y == 1).float()
    loss = 0.
    for c, m in ((1, prev == 1), (2, prev == 0)):
        mk = keep & m
        bce = F.binary_cross_entropy_with_logits(out[:,c],t,reduction='none')
        loss = loss+w*(bce*mk).sum()/mk.sum().clamp(min=1)
    cnt = torch.log1p((t*keep).sum((1,2)))
    return loss+cfg.get('aux_count',0.1)*F.smooth_l1_loss(model.count_pred,cnt)


@torch.no_grad()
def predict(model, X, cfg, bs=256):
    model.eval()
    out, sec = [], []
    tta = cfg.get('tta','none')
    for s in range(0,len(X),bs):
        p = to_phys(X[s:s+bs])
        views = [(False,False)]
        if tta in ('h','hv'):
            views.append((True,False))
        if tta == 'hv':
            views += [(False,True),(True,True)]
        acc, sacc = 0, 0
        for hf, vf in views:
            q = p.clone()
            if hf:
                q = q.flip(-1)
                q[:,9] = -q[:,9]
                q[:,13] = -q[:,13]
            if vf:
                q = q.flip(-2)
                q[:,10] = -q[:,10]
                q[:,12] = -q[:,12]
            o = model(features(q,cfg['feats']))[:,0].float()
            if hf:
                o = o.flip(-1)
            if vf:
                o = o.flip(-2)
            acc = acc+o
            if hasattr(model,'sec'):
                sl = model.sec_logit.float()
                if hf:
                    sl = sl[:,HP]
                if vf:
                    sl = sl[:,VP]
                sacc = sacc+sl
        out.append((acc/len(views)).sigmoid().cpu())
        if hasattr(model,'sec'):
            sec.append((sacc/len(views)).sigmoid().cpu())
    if hasattr(model,'sec'):
        model.sec_prob = torch.cat(sec).numpy()   # (N,8), read by run()
    return torch.cat(out).numpy()


def train_folds(x, k=5):
    # folds blocked by coarse region-day weather fingerprint (tile-mean pdsi, erc, tmmx, sph).
    # location groups are not merged in: union-find over both chains everything into one blob,
    # and same-location/different-day twins carry no label signal in the leakage analysis.
    x = x.astype(np.float32)
    key = np.stack([np.round(x[:,1].mean((1,2))), np.round(x[:,9].mean((1,2))/10),
                    np.round(x[:,7].mean((1,2))/3), np.round(x[:,4].mean((1,2))/0.002)],1)
    _, fp = np.unique(key,axis=0,return_inverse=True)
    fp = fp.ravel()
    sizes = np.bincount(fp)
    fold = np.zeros(len(x),int)
    load = np.zeros(k)
    for c in np.argsort(-sizes):   # greedy balance, biggest keys first
        f = int(np.argmin(load))
        fold[fp == c] = f
        load[f] += sizes[c]
    return fold


def _load_training_data(cfg, device):
    train_data = np.load(ROOT/'data/ndws_train.npz')
    train_inputs, train_labels = train_data['x'], train_data['y']
    heldout_indices = None
    heldout_inputs = None
    if cfg.get('fold') is not None:
        fold = train_folds(train_inputs)
        heldout_indices = np.nonzero(fold == cfg['fold'])[0]
        heldout_inputs = torch.as_tensor(train_inputs[heldout_indices]).to(device)
        keep = fold != cfg['fold']
        train_inputs, train_labels = train_inputs[keep], train_labels[keep]
    if cfg.get('data') in ('ext','joint'):
        # deduped NDWS North America 2012-2023 extension 
        ext = np.load(ROOT/'data/ext/ext_clean.npz')
        new = ~ext['same_tile_day']   # exact copies of NDWS train tile-days add nothing
        if cfg['data'] == 'ext':
            train_inputs, train_labels = ext['x'][new], ext['y'][new]
        else:
            train_inputs, train_labels = np.concatenate([train_inputs, ext['x'][new]]), np.concatenate(
                [train_labels, ext['y'][new]]
            )
    if cfg.get('data') == 'mndws':
        # pretraining only: mNDWS 1 km 32x32 tiles , all three of its splits, minus tiles
        # that share a fire with NDWS val/test or can't be located 
        zs = [np.load(ROOT/f'data/mndws/mndws_{s}.npz') for s in ('train','eval','test')]
        ks = [np.load(ROOT/f'data/mndws/mndws_{s}_keep.npy') for s in ('train','eval','test')]
        train_inputs = np.concatenate([z['x'][k] for z, k in zip(zs,ks)])
        train_labels = np.concatenate([z['y'][k] for z, k in zip(zs,ks)])
    if cfg.get('frac'):
        # nested subsets (same permutation for every seed/fraction) for learning curves
        keep = np.sort(np.random.default_rng(12345).permutation(len(train_inputs))[:int(cfg['frac']*len(train_inputs))])
        train_inputs, train_labels = train_inputs[keep], train_labels[keep]
    return train_inputs, train_labels, heldout_indices, heldout_inputs


def _prepare_validation(cfg):
    val_data = np.load(ROOT/'data/ndws_val.npz')
    crop_offsets = None
    val_labels, val_inputs = val_data['y'], val_data['x']
    # spread target for selection/reporting: 5 km band, centre 5x5 dropped (src/spread.py 'centre')
    geo_v = SP.geometry(val_inputs[:,11])
    band_targets = SP.target(val_labels,val_inputs[:,11],geo_v,km=5,mask_centre=True)
    main_band_targets = SP.target(val_labels,val_inputs[:,11],geo_v,km=5)
    if cfg.get('crop'):
        # fixed window per val tile; band rebuilt on the window so targets are what the net sees.
        # centre 5x5 goes to -1 before cropping since (32,31) moves with the window
        c = cfg['crop']
        crop_offsets = windows(len(val_labels), c=c)
        yc = val_labels.copy()
        yc[:,30:35,29:34] = -1
        val_inputs = cut(val_inputs, crop_offsets, c=c)
        geo_v = SP.geometry(val_inputs[:,11])
        band_targets = SP.target(cut(yc, crop_offsets, c=c),val_inputs[:,11],geo_v,km=5)
        main_band_targets = SP.target(cut(val_labels, crop_offsets, c=c),val_inputs[:,11],geo_v,km=5)
        val_labels = cut(val_labels, crop_offsets, c=c)
    return val_inputs, val_labels, band_targets, main_band_targets, crop_offsets


def _train_epoch(model, ema, train_tensor, label_tensor, sectors, cfg, optimizer, scheduler, generator, device):
    batch_size = cfg['bs']
    model.train()
    permutation = torch.randperm(len(train_tensor),generator=generator).to(device)
    total_loss = 0.
    for s in range(0,len(train_tensor),batch_size):
        i = permutation[s:s+batch_size]
        xb = to_phys(train_tensor[i]) if sectors is None else torch.cat((to_phys(train_tensor[i]),sectors[i][:,None]),1)
        p, y = augment(xb,label_tensor[i].clone(),generator,cfg['aug'])
        if cfg.get('crop') and p.shape[-1] > cfg['crop']:
            p, y = crop(p,y,cfg['crop'],generator)
        if cfg.get('cutout',0):
            # drop a random square of inputs (not of labels)
            B, H = len(p), p.shape[-1]
            c = torch.randint(0,H,(B,2),generator=generator).to(device)
            r = cfg['cutout']//2
            yy = torch.arange(H,device=device)
            m = ((yy[None,:,None]-c[:,0,None,None]).abs() <= r) & ((yy[None,None,:]-c[:,1,None,None]).abs() <= r)
            keepb = (torch.rand(B,generator=generator) < 0.5).to(device)[:,None,None]
            p[:,:11] = p[:,:11]*~(m & keepb)[:,None]
        z = features(p,cfg['feats'])
        out = model(z)
        loss = loss_fn(out[:,0],y,cfg,p)
        if cfg.get('aux'):
            loss = loss+aux_loss(model,out,y,p[:,11],cfg)
        if cfg.get('sector_aux'):
            loss = loss+cfg['sector_aux']*F.binary_cross_entropy_with_logits(model.sec_logit,sector_target(p,y))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.get('clip'):
            nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'])
        optimizer.step()
        scheduler.step()
        if ema is not None:
            with torch.no_grad():
                for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
                    if a.dtype.is_floating_point:
                        a.mul_(cfg['ema']).add_(b,alpha=1-cfg['ema'])
                    else:
                        a.copy_(b)
        total_loss += float(loss)*len(i)
    return total_loss


def _fit(
    model,
    ema,
    train_tensor,
    label_tensor,
    val_tensor,
    sectors,
    search_indices,
    val_labels,
    band_targets,
    cfg,
    optimizer,
    scheduler,
    generator,
    device,
    started,
):
    epochs = cfg['epochs']
    best, best_epoch, best_state, curve = -1, -1, None, []
    top = []   # (score, epoch, state) of the topk_avg best epochs
    top_count = cfg.get('topk_avg',1)
    for epoch in range(epochs):
        total_loss = _train_epoch(
            model, ema, train_tensor, label_tensor, sectors, cfg, optimizer, scheduler, generator, device
        )
        selection_model = ema if ema is not None else model
        search_probs = predict(
            selection_model, val_tensor[torch.as_tensor(search_indices, device=device)], dict(cfg, tta='none')
        )
        ap = (
            ap_pooled(search_probs, band_targets[search_indices])
            if cfg.get('select') == 'band'
            else ap_pooled(search_probs, val_labels[search_indices])
        )
        curve.append(round(ap,5))
        print(
            f"{cfg['name']} ep{epoch+1} loss={total_loss/len(train_tensor):.5f} ap_search={ap:.4f}"
            f" t={time.time()-started:.0f}s",
            flush=True,
        )
        if ap > best:
            best, best_epoch = ap, epoch+1
            best_state = {k:v.detach().clone() for k,v in selection_model.state_dict().items()}
        if top_count > 1:
            top.append((ap,epoch+1,{k:v.detach().clone() for k,v in selection_model.state_dict().items()}))
            top = sorted(top,key=lambda r: -r[0])[:top_count]
    return best_state, best_epoch, top, curve


def _save_results(model, best_state, best_epoch, top, curve, val_tensor, val_labels, band_targets, main_band_targets,
                  search_indices, confirm_indices, crop_offsets, heldout_indices, heldout_inputs, cfg, started):
    top_count = cfg.get('topk_avg',1)
    out = ROOT/'climb/runs'/cfg['name']
    out.mkdir(parents=True,exist_ok=True)
    model.load_state_dict(best_state)
    if cfg.get('tta','none') != 'none':
        np.save(out/'probs_val_notta.npy',predict(model,val_tensor,dict(cfg,tta='none')).astype(np.float16))
    val_probs = predict(model,val_tensor,cfg)
    sector_probs = getattr(model,'sec_prob',None)
    if top_count > 1:
        # average probabilities of the top-k epochs; keep the single-best map for a paired read
        np.save(out/'probs_val_best.npy',val_probs.astype(np.float16))
        maps, secs = [], []
        for _, _, sd in top:
            model.load_state_dict(sd)
            maps.append(predict(model,val_tensor,cfg))
            secs.append(getattr(model,'sec_prob',None))
        val_probs = np.mean(maps,0)
        if sector_probs is not None:
            sector_probs = np.mean(secs,0)
        model.load_state_dict(best_state)
    band = dict(
        band_search=ap_pooled(val_probs[search_indices], band_targets[search_indices]),
        band_confirm=ap_pooled(val_probs[confirm_indices], band_targets[confirm_indices]),
        band_full=ap_pooled(val_probs, band_targets),
        band_main_full=ap_pooled(val_probs, main_band_targets),
    )
    res = dict(
        name=cfg['name'],
        ap_full=ap_pooled(val_probs, val_labels),
        ap_search=ap_pooled(val_probs[search_indices], val_labels[search_indices]),
        ap_confirm=ap_pooled(val_probs[confirm_indices], val_labels[confirm_indices]),
        **band,
        best_ep=best_epoch,
        top_eps=[r[1] for r in top],
        wall=round(time.time() - started),
        params=sum(p.numel() for p in model.parameters()),
        curve=curve,
        cfg=cfg,
    )
    np.save(out/'probs_val.npy',val_probs.astype(np.float16))
    if sector_probs is not None:
        np.save(out/'probs_sec_val.npy',sector_probs.astype(np.float32))
    if cfg.get('crop'):
        np.save(out/'crop_off.npy',crop_offsets)
    if heldout_indices is not None:
        np.save(out/'oof_idx.npy',heldout_indices)
        np.save(out/'probs_oof.npy',predict(model,heldout_inputs,cfg).astype(np.float16))
    torch.save(best_state,out/'model.pt')
    # Save top-k states so the checkpoint ensemble can be rebuilt on new inputs.
    if top_count > 1:
        torch.save([sd for _,_,sd in top],out/'model_topk.pt')
    (out/'metrics.json').write_text(json.dumps(res,indent=1))
    with open(ROOT/'climb/results.tsv','a') as f:
        f.write(
            '\t'.join(
                [
                    cfg['name'],
                    f"{res['ap_search']:.4f}",
                    f"{res['ap_confirm']:.4f}",
                    f"{res['ap_full']:.4f}",
                    str(best_epoch),
                    str(res['wall']),
                    json.dumps({k: v for k, v in cfg.items() if k != 'name'}),
                ]
            )
            + '\n'
        )
    print('RESULT',json.dumps({k:v for k,v in res.items() if k not in ('cfg','curve')}),flush=True)
    return res


def run(cfg):
    """Train on native tiles, select on val_search, and save validation artifacts."""
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    device = get_device()
    train_inputs, train_labels, heldout_indices, heldout_inputs = _load_training_data(cfg, device)
    val_inputs, val_labels, band_targets, main_band_targets, crop_offsets = _prepare_validation(cfg)
    # sector of the nearest burning px per train cell (only for the sector head)
    sectors = (
        torch.as_tensor(SP.geometry(train_inputs[:, 11])['sector'].astype(np.float32)).to(device)
        if cfg.get('sector_aux')
        else None
    )
    if cfg.get('mask_centre') is not None:
        # drop the sampled next-day detection pixel (row 32, col 31) and its neighbourhood from loss,
        # selection and reported AP (all metrics for these runs are centre-masked)
        r = cfg['mask_centre']
        train_labels, val_labels = train_labels.copy(), val_labels.copy()
        train_labels[:,32-r:33+r,31-r:32+r] = -1
        val_labels[:,32-r:33+r,31-r:32+r] = -1
    train_tensor = torch.as_tensor(train_inputs).to(device)
    label_tensor = torch.as_tensor(train_labels).to(device)
    val_tensor = torch.as_tensor(np.ascontiguousarray(val_inputs)).to(device)
    halves = json.load(open(ROOT/'data/splits/val_halves.json'))
    search_indices, confirm_indices = np.array(halves['val_search']), np.array(halves['val_confirm'])
    in_ch = features(to_phys(train_tensor[:2]),cfg['feats']).shape[1]
    model = build(cfg,in_ch).to(device)
    if cfg.get('init'):
        model.load_state_dict(torch.load(ROOT/cfg['init'],map_location=device))
    ema = copy.deepcopy(model) if cfg.get('ema') else None
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    batch_size, epochs = cfg['bs'], cfg['epochs']
    steps = epochs*((len(train_tensor)+batch_size-1)//batch_size)
    warm = int(0.03*steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda i: min(1, (i + 1) / max(warm, 1)) * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(i, steps) / steps))),
    )
    generator = torch.Generator().manual_seed(cfg['seed'])
    started = time.time()
    best_state, best_epoch, top, curve = _fit(
        model,
        ema,
        train_tensor,
        label_tensor,
        val_tensor,
        sectors,
        search_indices,
        val_labels,
        band_targets,
        cfg,
        optimizer,
        scheduler,
        generator,
        device,
        started,
    )
    return _save_results(
        model, best_state, best_epoch, top, curve, val_tensor, val_labels, band_targets, main_band_targets,
        search_indices, confirm_indices, crop_offsets, heldout_indices, heldout_inputs, cfg, started)


BASE = dict(model='small',feats=[],aug='h',lr=1e-3,wd=1e-4,bs=64,epochs=15,alpha=1.,seed=0,tta='none')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--set',default='{}')
    a = ap.parse_args()
    cfg = dict(BASE,**json.loads(a.set))
    cfg['name'] = a.name
    run(cfg)
