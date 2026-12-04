import hashlib

import torch
from torch import nn

from src.constants import DATA_STATS
from src.data import Warp
from src.models import SmallUNet


class DualFrameUNet(nn.Module):
    def __init__(self, in_ch=14, dropout=0, mode='wind'):
        super().__init__()
        self.mode = mode
        self.trunk = SmallUNet(in_ch, dropout)
        self.trunk.head = nn.Identity()
        self.gate = nn.Conv2d(64, 1, 1)
        self.head = nn.Conv2d(32, 1, 1)

    def _angle(self, x):
        if self.mode == 'placebo':
            row, col = (x.shape[-2]-64)//2, (x.shape[-1]-64)//2
            mean, std = DATA_STATS['elevation'][2:]
            # d-026: hash visible integer metres, including flips; not r7b's raw-tile hash
            elevation = (x[:, 0, row:row+64, col:col+64].detach().float().cpu()*std+mean).round()
            angles = [int.from_bytes(hashlib.blake2b(tile.tobytes(), digest_size=8).digest(),
                                     'little')/2**64*2*torch.pi
                      for tile in elevation.numpy().astype('<i2')]
            return torch.as_tensor(angles, device=x.device, dtype=x.dtype)
        valid = x[:, 12]
        n = valid.sum((1, 2)).clamp_min(1)
        u = (x[:, 9]*valid).sum((1, 2))/n
        v = (x[:, 10]*valid).sum((1, 2))/n
        moving = u.square()+v.square() > 1e-12
        # avoid atan2(0,0), including its undefined backward on calm tiles
        theta = torch.atan2(torch.where(moving, u, 0), torch.where(moving, v, 1))
        return theta if self.mode == 'wind' else torch.zeros_like(theta)

    def _rotate(self, x, theta, mode='bilinear'):
        warp = Warp(canvas=x.shape[-1], device=x.device)
        grid, quarter = warp._grid(theta, torch.zeros_like(theta, dtype=torch.bool))
        return warp._sample(x, grid, quarter, mode)

    def _aligned_input(self, x, theta):
        c, s = theta.cos()[:, None, None], theta.sin()[:, None, None]
        # same vector rotation as Warp.inputs: wind to-angle becomes theta_to-theta
        u = x[:, 9]*c-x[:, 10]*s
        v = x[:, 9]*s+x[:, 10]*c
        vectors = torch.cat((x[:, :9], u[:, None], v[:, None], x[:, 11:]), 1)
        aligned = self._rotate(vectors, theta)
        masks = self._rotate(x[:, 11:13], theta, mode='nearest')
        return torch.cat((aligned[:, :11], masks, aligned[:, 13:]), 1)

    def forward(self, x):
        theta = self._angle(x)
        aligned = self._aligned_input(x, theta)
        north, wind = self.trunk(torch.cat((x, aligned), 0)).chunk(2, dim=0)
        wind = self._rotate(wind, -theta)
        gate = self.gate(torch.cat((north, wind), 1)).sigmoid()
        return self.head(gate*north+(1-gate)*wind)
