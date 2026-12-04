"""Adapted from https://github.com/SongweiGe/TATS
Stripped version of https://github.com/richzhang/PerceptualSimilarity/tree/master/models"""

import os

import lpips as lpips_pip   # the pip package, for its linear-layer weights
import torch
import torch.nn as nn
from torchvision import models


class LPIPS(nn.Module):
    """Learned perceptual metric on VGG16 features; frozen."""

    def __init__(self):
        super().__init__()
        self.scaling_layer = ScalingLayer()
        self.net = vgg16()
        self.lin0 = NetLinLayer(64)
        self.lin1 = NetLinLayer(128)
        self.lin2 = NetLinLayer(256)
        self.lin3 = NetLinLayer(512)
        self.lin4 = NetLinLayer(512)
        # the file holds the lin layers only
        weights = os.path.join(os.path.dirname(lpips_pip.__file__), "weights", "v0.1", "vgg.pth")
        self.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        self.requires_grad_(False)

    def forward(self, input, target):
        outs0, outs1 = self.net(self.scaling_layer(input)), self.net(self.scaling_layer(target))
        lins = [self.lin0, self.lin1, self.lin2, self.lin3, self.lin4]
        diffs = [(normalize_tensor(o0) - normalize_tensor(o1)) ** 2 for o0, o1 in zip(outs0, outs1)]
        res = [lin.model(d).mean([2, 3], keepdim=True) for lin, d in zip(lins, diffs)]
        val = res[0]
        for r in res[1:]:
            val += r
        return val


class ScalingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('shift', torch.Tensor([-.030, -.088, -.188])[None, :, None, None])
        self.register_buffer('scale', torch.Tensor([.458, .448, .450])[None, :, None, None])

    def forward(self, inp):
        return (inp - self.shift) / self.scale


class NetLinLayer(nn.Module):
    """Dropout, then a 1x1 conv to one channel."""

    def __init__(self, chn_in):
        super().__init__()
        self.model = nn.Sequential(nn.Dropout(), nn.Conv2d(chn_in, 1, 1, stride=1, padding=0, bias=False))


class vgg16(nn.Module):
    """ImageNet VGG16 features, returned after relu1_2, relu2_2, relu3_3, relu4_3, relu5_3."""

    def __init__(self):
        super().__init__()
        features = models.vgg16(pretrained=True).features
        for n, (start, stop) in enumerate([(0, 4), (4, 9), (9, 16), (16, 23), (23, 30)], 1):
            block = nn.Sequential()
            for i in range(start, stop):
                block.add_module(str(i), features[i])
            setattr(self, f"slice{n}", block)

    def forward(self, x):
        outs = []
        for n in range(1, 6):
            x = getattr(self, f"slice{n}")(x)
            outs.append(x)
        return outs


def normalize_tensor(x, eps=1e-10):
    norm_factor = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True))
    return x/(norm_factor+eps)
