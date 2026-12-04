import math

import torch
from torch import nn
import torch.nn.functional as F


class LiftConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_ch, in_ch, 3, 3))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        w = self.weight
        w = torch.cat((w, torch.rot90(w, 1, (-2,-1)),
                       torch.rot90(w, 2, (-2,-1)), torch.rot90(w, 3, (-2,-1))))
        y = F.conv2d(x, w, padding=1)
        return y.reshape(x.shape[0], 4, -1, *x.shape[-2:])


class GroupConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_ch, 4, in_ch, 3, 3))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        w = self.weight
        # output g uses input h through the rotated kernel indexed by h-g
        w = torch.cat((w.flatten(1, 2),
                       torch.rot90(w.roll(1, 1), 1, (-2,-1)).flatten(1, 2),
                       torch.rot90(w.roll(2, 1), 2, (-2,-1)).flatten(1, 2),
                       torch.rot90(w.roll(3, 1), 3, (-2,-1)).flatten(1, 2)))
        y = F.conv2d(x.flatten(1, 2), w, padding=1)
        return y.reshape(x.shape[0], 4, -1, *x.shape[-2:])


class GroupNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.norm(x.flatten(0, 1)).reshape_as(x)


class GroupBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0):
        super().__init__()
        self.conv1 = GroupConv(in_ch, out_ch)
        self.norm1 = GroupNorm(out_ch)
        self.conv2 = GroupConv(out_ch, out_ch)
        self.norm2 = GroupNorm(out_ch)
        self.dropout = dropout

    def forward(self, x):
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        # one dropout mask per feature, shared over the four orientations
        return F.dropout3d(x.transpose(1, 2), self.dropout, self.training).transpose(1, 2)


def pool(x):
    y = F.max_pool2d(x.flatten(0, 1), 2)
    return y.reshape(*x.shape[:3], *y.shape[-2:])


def up(x):
    y = F.interpolate(x.flatten(0, 1), scale_factor=2, mode='nearest')
    return y.reshape(*x.shape[:3], *y.shape[-2:])


class P4UNet(nn.Module):
    def __init__(self, in_ch=14, dropout=0, north=False):
        super().__init__()
        self.north = north
        self.lift = LiftConv(in_ch-1+2*int(north), 16)
        self.lift_norm = GroupNorm(16)
        self.enc1 = GroupConv(16+int(north), 16)
        self.enc1_norm = GroupNorm(16)
        self.enc2 = GroupBlock(16, 32)
        self.enc3 = GroupBlock(32, 64)
        self.enc4 = GroupBlock(64, 128)
        self.dec3 = GroupBlock(192, 64, dropout)
        self.dec2 = GroupBlock(96, 32, dropout)
        self.dec1 = GroupBlock(48, 16, dropout)
        self.head = nn.Conv2d(16, 1, 1)
        self.register_buffer('north_axis', torch.tensor([1.,0.,0.,0.]).reshape(1,4,1,1,1))

    def forward(self, x):
        speed = torch.linalg.vector_norm(x[:,9:11], dim=1, keepdim=True)*x[:,12:13]
        z = torch.cat((x[:,:9], speed, x[:,11:]), 1)
        if self.north:
            z = torch.cat((z, x[:,9:11]), 1)
        a = F.relu(self.lift_norm(self.lift(z)))
        if self.north:
            # fixed north is a constant orientation field, not a rotating scalar
            anchor = self.north_axis.expand(a.shape[0], -1, -1, *a.shape[-2:])
            a = torch.cat((a, anchor), 2)
        a = F.relu(self.enc1_norm(self.enc1(a)))
        b = self.enc2(pool(a))
        c = self.enc3(pool(b))
        d = self.enc4(pool(c))
        c = self.dec3(torch.cat((up(d), c), 2))
        b = self.dec2(torch.cat((up(c), b), 2))
        a = self.dec1(torch.cat((up(b), a), 2))
        return self.head(a.mean(1))
