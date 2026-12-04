import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.constants import DATA_STATS, INPUT_FEATURES


DATA_DIR = Path(__file__).resolve().parents[1]/'data'
CONTINUOUS = (0, 1, 2, 3, 4, 6, 7, 9, 10)


def load_split(split):
    with np.load(DATA_DIR/f'ndws_{split}.npz') as data:
        x, y = data['x'], data['y']
    return x, y


def wind_to_angle(x):
    th = np.deg2rad(np.mod(x[:, 5].astype(np.float64)+180, 360))
    speed = x[:, 8].astype(np.float64)
    u = (speed*np.sin(th)).sum(axis=(1, 2))
    v = (speed*np.cos(th)).sum(axis=(1, 2))
    angle = np.mod(np.arctan2(u, v), 2*np.pi).astype(np.float32)
    return np.mod(angle, np.float32(2*np.pi))


def tile_speed(x):
    return x[:, 8].mean(axis=(1, 2), dtype=np.float32)


def placebo_angle(x):
    return np.array([
        int.from_bytes(hashlib.sha256(np.asarray(tile, dtype='<f4').tobytes()).digest()[:8],
                       'little')/2**64*2*np.pi
        for tile in x[:, 0]
    ], dtype=np.float32)


def angle_schedule(mode, x_np, rng, train, **kw):
    n = len(x_np)
    if mode == 'none' or (not train and mode in ('random', 'randrot90')):
        angle = np.zeros(n)
    elif mode == 'random':
        angle = rng.uniform(0, 2*np.pi, n)
    elif mode == 'randrot90':
        angle = rng.choice(4, size=n)*(np.pi/2)
    elif mode == 'placebo':
        angle = placebo_angle(x_np)
    elif mode in ('aligned', 'snap90', 'snap45', 'aligned90', 'jitter', 'tau'):
        angle = wind_to_angle(x_np)
        if mode in ('snap90', 'snap45', 'aligned90'):
            step = np.pi/4 if mode == 'snap45' else np.pi/2
            angle = np.mod(np.floor(angle.astype(np.float64)/step+0.5)*step, 2*np.pi)
        elif mode == 'jitter' and train:
            delta = np.deg2rad(kw.get('delta', 15))
            angle = angle+rng.uniform(-delta, delta, n)
        elif mode == 'tau':
            angle = np.where(tile_speed(x_np) >= kw.get('tau', 1), angle, 0)
    else:
        raise ValueError(f'unknown angle mode: {mode}')
    return np.asarray(angle, dtype=np.float32)


class Warp:
    def __init__(self, canvas=96, device='cpu'):
        self.canvas = canvas
        self.device = torch.device(device)
        stats = torch.tensor([DATA_STATS[INPUT_FEATURES[i]] for i in CONTINUOUS],
                             device=self.device, dtype=torch.float32)
        self.lo, self.hi, self.mean, self.std = stats.T[:, None, :, None, None]

    def _grid(self, theta, flip, inverse=False):
        theta = theta.to(device=self.device, dtype=torch.float32)
        flip = flip.to(device=self.device, dtype=torch.bool)
        c, s = theta.cos(), theta.sin()
        # make the quarter-turn replicate interpolation-free, including theta=0
        quarter = (theta/(torch.pi/2)-torch.round(theta/(torch.pi/2))).abs() < 1e-6
        c = torch.where(quarter, c.round(), c)
        s = torch.where(quarter, s.round(), s)
        f = torch.where(flip, -1., 1.)
        z = torch.zeros_like(c)
        if inverse:
            matrix = torch.stack((f*c, f*s, z, -s, c, z), dim=1)
        else:
            # output -> input: undo the mirror, then undo the rotation
            matrix = torch.stack((c*f, -s, z, s*f, c, z), dim=1)
        grid = F.affine_grid(matrix.reshape(-1, 2, 3),
                             (len(theta), 1, self.canvas, self.canvas), align_corners=False)
        return grid, quarter

    def _sample(self, x, grid, quarter, mode):
        warped = F.grid_sample(x, grid, mode=mode, padding_mode='zeros', align_corners=False)
        if mode == 'bilinear':
            # grid_sample's float32 identity can blur by >1e-6; gather exact lattice turns
            ij = torch.round((grid+1)*(self.canvas/2)-0.5).long()
            inside = ((ij >= 0) & (ij < self.canvas)).all(dim=-1)
            ij = ij.clamp(0, self.canvas-1)
            index = (ij[..., 1]*self.canvas+ij[..., 0]).flatten(1)
            exact = x.flatten(2).gather(2, index[:, None].expand(-1, x.shape[1], -1))
            exact = exact.reshape_as(warped)*inside[:, None]
            warped = torch.where(quarter[:, None, None, None], exact, warped)
        return warped

    def _pad(self, x):
        p = (self.canvas-64)//2
        return F.pad(x, (p, self.canvas-64-p, p, self.canvas-64-p))

    def inputs(self, xb, theta, flip):
        xb = xb.to(device=self.device, dtype=torch.float32)
        theta = theta.to(device=self.device, dtype=torch.float32)
        flip = flip.to(device=self.device, dtype=torch.bool)
        continuous = (xb[:, CONTINUOUS].clamp(self.lo, self.hi)-self.mean)/self.std
        angle = torch.deg2rad(xb[:, 5]+180)-theta[:, None, None]
        u, v = xb[:, 8]*angle.sin()/4, xb[:, 8]*angle.cos()/4
        u = torch.where(flip[:, None, None], -u, u)
        continuous = self._pad(torch.cat((continuous, u[:, None], v[:, None]), dim=1))
        masks = self._pad(torch.stack((xb[:, 11], torch.ones_like(xb[:, 11])), dim=1))
        grid, quarter = self._grid(theta, flip)
        continuous = self._sample(continuous, grid, quarter, 'bilinear')
        masks = self._sample(masks, grid, quarter, 'nearest')
        return torch.cat((continuous, masks, torch.zeros_like(masks[:, :1])), dim=1)

    def labels(self, yb, theta, flip):
        yb = yb.to(device=self.device, dtype=torch.float32)
        grid, quarter = self._grid(theta, flip)
        # shift so zero-padding becomes the unknown label after sampling
        y = self._sample(self._pad(yb[:, None]+1), grid, quarter, 'nearest')-1
        return y[:, 0].to(torch.int8)

    def unwarp(self, pb, theta, flip):
        pb = pb.to(device=self.device, dtype=torch.float32)
        grid, quarter = self._grid(theta, flip, inverse=True)
        p = (self.canvas-64)//2
        return self._sample(pb[:, None], grid, quarter, 'bilinear')[:, 0, p:p+64, p:p+64]
