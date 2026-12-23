"""Small RGB-only U-Net. Output is a full-resolution, single-channel logit map."""

import torch
import torch.nn.functional as F
from torch import nn


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.down1 = block(3, width)
        self.down2 = block(width, 2 * width)
        self.down3 = block(2 * width, 4 * width)
        self.bridge = block(4 * width, 8 * width)
        self.up3 = block(12 * width, 4 * width)
        self.up2 = block(6 * width, 2 * width)
        self.up1 = block(3 * width, width)
        self.out = nn.Conv2d(width, 1, 1)

    @staticmethod
    def merge(features, skip):
        up = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((up, skip), 1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.down3(F.max_pool2d(b, 2))
        h = self.bridge(F.max_pool2d(c, 2))
        h = self.up3(self.merge(h, c))
        h = self.up2(self.merge(h, b))
        return self.out(self.up1(self.merge(h, a)))[:, 0]


def tensor(rgb, device):
    """Convert a uint8 NHWC batch, including the batch of one used at inference."""
    x = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2)
    return x.float().div_(127.5).sub_(1.0)


def select_device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)
