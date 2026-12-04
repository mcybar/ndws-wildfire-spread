import torch
from torch import nn
import torch.nn.functional as F

from src.models import SmallUNet


def wind_features(x):
    valid = x[:,12:13]
    wind = torch.where(valid > 0, x[:,9:11], 0)
    count = valid.sum((2,3)).clamp_min(1)
    mean = (wind*valid).sum((2,3))/count
    speed = (torch.linalg.vector_norm(wind,dim=1,keepdim=True)*valid).sum((2,3))/count
    return torch.cat((mean,speed),1)


class FiLM(nn.Module):
    def __init__(self, hidden, channels):
        super().__init__()
        self.affine = nn.Linear(hidden,2*channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x, wind):
        gamma, beta = self.affine(wind).chunk(2,dim=1)
        # residual scale makes every decoder block exactly identity at init
        return x*(1+gamma[:,:,None,None])+beta[:,:,None,None]


class FilmUNet(SmallUNet):
    def __init__(self, in_ch=14, dropout=0, hidden=64):
        super().__init__(in_ch,dropout)
        self.wind_embed = nn.Sequential(nn.Linear(3,hidden), nn.ReLU(),
                                        nn.Linear(hidden,hidden), nn.ReLU())
        self.film3 = FiLM(hidden,128)
        self.film2 = FiLM(hidden,64)
        self.film1 = FiLM(hidden,32)

    def forward(self, x):
        wind = self.wind_embed(wind_features(x))
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a,2))
        c = self.enc3(F.max_pool2d(b,2))
        d = self.enc4(F.max_pool2d(c,2))
        c = self.film3(self.dec3(torch.cat((self.up3(d),c),1)),wind)
        b = self.film2(self.dec2(torch.cat((self.up2(c),b),1)),wind)
        a = self.film1(self.dec1(torch.cat((self.up1(b),a),1)),wind)
        return self.head(a)
