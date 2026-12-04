import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_ch, out_ch, dropout=0, norm='bn', pad='zeros'):
        # norm: bn (default), gn = GroupNorm(8), ln = GroupNorm(1), none (conv gets a bias instead)
        # pad: conv padding_mode; 'reflect' hides the tile edge that zero padding gives away (absolute position)
        def nrm(c):
            if norm == 'bn': return nn.BatchNorm2d(c)
            if norm == 'none': return nn.Identity()
            return nn.GroupNorm(8 if norm == 'gn' else 1,c)
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode=pad, bias=norm == 'none'),
            nrm(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode=pad, bias=norm == 'none'),
            nrm(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
        )


class SmallUNet(nn.Module):
    def __init__(self, in_ch=14, dropout=0, pad='zeros'):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, 32, pad=pad)
        self.enc2 = ConvBlock(32, 64, pad=pad)
        self.enc3 = ConvBlock(64, 128, pad=pad)
        self.enc4 = ConvBlock(128, 256, pad=pad)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128, dropout, pad=pad)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64, dropout, pad=pad)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32, dropout, pad=pad)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        d = self.enc4(F.max_pool2d(c, 2))
        c = self.dec3(torch.cat((self.up3(d), c), 1))
        b = self.dec2(torch.cat((self.up2(c), b), 1))
        return self.head(self.dec1(torch.cat((self.up1(b), a), 1)))


class HuotResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=False, dropout=0.1):
        super().__init__()
        self.path = nn.Sequential(
            nn.LeakyReLU(0.3), nn.Dropout(dropout),
            nn.MaxPool2d(2) if pool else nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.LeakyReLU(0.3), nn.Dropout(dropout),
            nn.Conv2d(in_ch if pool else out_ch, out_ch, 3, padding=1),
            nn.Dropout(dropout),
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride=2 if pool else 1)

    def forward(self, x):
        return self.path(x)+self.shortcut(x)


class HuotAE(nn.Module):
    # huot fig a-1; google-research next_day_wildfire_spread/models/cnn_autoencoder_model.py
    def __init__(self, in_ch=14, dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch,16,3,padding=1), nn.LeakyReLU(0.3),
            nn.Dropout(dropout), nn.Conv2d(16,16,3,padding=1),
        )
        self.shortcut = nn.Sequential(nn.Conv2d(in_ch,16,1), nn.Dropout(dropout))
        self.encoder = nn.Sequential(HuotResBlock(16,16,True,dropout),
                                     HuotResBlock(16,32,True,dropout),
                                     HuotResBlock(32,32,False,dropout))
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2,mode='nearest'), HuotResBlock(32,16,False,dropout),
            nn.Upsample(scale_factor=2,mode='nearest'), HuotResBlock(16,16,False,dropout),
            nn.Conv2d(16,1,1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(self.stem(x)+self.shortcut(x)))


def build_model(model='small_unet', in_ch=14, dropout=0):
    if model in ('small_unet', 'unet'):
        net = SmallUNet(in_ch, dropout)
    elif model in ('huot_ae', 'huot'):
        net = HuotAE(in_ch, dropout or 0.1)
    elif model == 'film_unet':
        from src.arch_film import FilmUNet
        net = FilmUNet(in_ch=in_ch, dropout=dropout)
    elif model in ('dualframe_unet', 'dualnorth_unet', 'dualplacebo_unet'):
        from src.arch_dual import DualFrameUNet
        net = DualFrameUNet(in_ch=in_ch, dropout=dropout,
                            mode={'dualframe_unet': 'wind', 'dualnorth_unet': 'north',
                                  'dualplacebo_unet': 'placebo'}[model])
    elif model in ('p4_unet', 'p4_unet_north'):
        from src.arch_p4 import P4UNet
        net = P4UNet(in_ch=in_ch, dropout=dropout, north=model == 'p4_unet_north')
    elif model in ('resnet18', 'smp_resnet18'):

        import segmentation_models_pytorch as smp
        net = smp.Unet(encoder_name='resnet18', encoder_weights=None,
                       in_channels=in_ch, classes=1)
    else:
        raise ValueError(f'unknown model: {model}')
    return net
