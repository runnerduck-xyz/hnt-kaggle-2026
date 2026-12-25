"""Track B MIL network definition (no side effects). Copied verbatim from trackb.py."""
import torch
from torch import nn
import torch.nn.functional as F
T, K, B = 500, 4, 8


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(256, 256, 3, padding=d, dilation=d, bias=False),
                               nn.BatchNorm1d(256), nn.ReLU(), nn.Conv1d(256, 256, 3, padding=1, bias=False),
                               nn.BatchNorm1d(256))

    def forward(self, x):
        return F.relu(x + self.f(x))


class MIL(nn.Module):
    def __init__(self, inch=80):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(inch, 256, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(256), nn.ReLU(),
                                  Residual(1), Residual(2), Residual(3), Residual(4))
        self.expand = nn.Sequential(nn.Conv1d(256, 768, 1), nn.BatchNorm1d(768), nn.ReLU())
        self.att = nn.Sequential(nn.Conv1d(256, 64, 1), nn.Tanh(), nn.Conv1d(64, 1, 1))
        self.crop = nn.Sequential(nn.Linear(1536, 384), nn.BatchNorm1d(384), nn.ReLU())
        self.clipatt = nn.Sequential(nn.Linear(384, 64), nn.Tanh(), nn.Linear(64, 1))
        self.drop = nn.Dropout(.4)
        self.cat = nn.Linear(768, 12)
        self.lang = nn.Linear(768, 5)

    def crops(self, x):  # x: (N,80,T) -> (N,384)
        h = self.body(x)
        w = self.att(h).float().softmax(-1)
        z = self.expand(h).float()
        m = (z * w).sum(-1)
        s = ((z.square() * w).sum(-1) - m.square()).clamp_min(1e-5).sqrt()
        return self.crop(torch.cat([m, s], 1))

    def pool(self, v, sizes):  # v: (sum sizes, 384)
        out = []
        for part in v.split(sizes):
            a = self.clipatt(part).softmax(0)
            m = (a * part).sum(0)
            s = ((a * part.square()).sum(0) - m.square()).clamp_min(1e-5).sqrt()
            out.append(torch.cat([m, s]))
        u = self.drop(torch.stack(out))
        return self.cat(u), self.lang(u)


def front(x):
    return (x - .9 * x.mean(2, keepdim=True)) / 3




def front_abs(x):
    # trackb_abs.py: centered view plus uncentered log-mel (160 channels)
    return torch.cat([(x - .9 * x.mean(2, keepdim=True)) / 3, x / 3], 1)


def front_abs(x):
    # absolute-level variant (trackb_abs.py): centered view plus uncentered log-mel
    return torch.cat([(x - .9 * x.mean(2, keepdim=True)) / 3, x / 3], 1)
