"""Track B: category-primary multiple-instance network, trained from scratch.

Per clip, K random 10 s crops pass through a residual TDNN body; crop
embeddings are attention-pooled into one clip vector; heads predict category
(main, 0.75) and language (aux, 0.25). Category-balanced (sqrt-inverse)
clip sampling. Grouped folds from grouped_01/folds.csv. Train-only data.

Usage: python trackb.py <fold|all> [seed]
Writes trackb/<key>.safetensors and, for a fold, held-out logits npz.
"""
import os, sys, time, math, csv, hashlib, json
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file

R = Path(__file__).resolve().parent
ROOT = R.parent
G1, G2 = ROOT / 'grouped_01', ROOT / 'grouped_02'
assert 'No test leakage' in (ROOT / 'RULES_GUARD.md').read_text(encoding='utf-8')
assert hashlib.sha256((G1 / 'folds.csv').read_bytes()).hexdigest() == 'b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab'
rows = list(csv.DictReader((G1 / 'folds.csv').open()))
ids = np.array([r['Id'] for r in rows])
fold = np.array([int(r['fold']) for r in rows])
LANG = 'ar en es fr zu'.split()
CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
        'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
y = np.array([LANG.index(r['language']) for r in rows])
c = np.array([CATS.index(r['categories']) for r in rows])
n = len(ids)
dev = 'cuda'
torch.backends.cudnn.benchmark = False
start = time.perf_counter()


def log(*a):
    print(time.strftime('%H:%M:%S'), round(time.perf_counter() - start, 1), *a, flush=True)


length = np.load(G2 / 'lengths.npy')
assert np.array_equal(np.load(G2 / 'net.npz')['ids'], ids)
offset = np.cumsum(np.r_[0, length[:-1]])
T, K, B = 500, 4, 8
STEPS = int(os.environ.get('TRACKB_STEPS', 6000))


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(256, 256, 3, padding=d, dilation=d, bias=False),
                               nn.BatchNorm1d(256), nn.ReLU(), nn.Conv1d(256, 256, 3, padding=1, bias=False),
                               nn.BatchNorm1d(256))

    def forward(self, x):
        return F.relu(x + self.f(x))


class MIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(80, 256, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(256), nn.ReLU(),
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


def main():
    which = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    key = f'milv2_{which}_{seed}'
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = np.memmap(G2 / 'mel.bin', mode='c', dtype='uint8').reshape(-1, 80)
    audio = torch.from_numpy(cache).to(dev)
    del cache
    t = torch.arange(T, device=dev)
    freq = torch.arange(80, device=dev)
    L = torch.tensor(length, device=dev)
    O = torch.tensor(offset, device=dev)
    tr = np.arange(n) if which == 'all' else np.flatnonzero(fold != int(which))
    counts = np.bincount(c[tr], minlength=12)
    prob = (counts.astype(float) ** -.5)[c[tr]]
    prob /= prob.sum()
    net = MIL().to(dev)
    params = sum(p.numel() for p in net.parameters())
    log(key, 'params', params, 'steps', STEPS)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.03)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS))) + 1e-3)
    Yc = torch.tensor(c, device=dev)
    Yl = torch.tensor(y, device=dev)

    def read(st):
        return audio[st[:, None] + t].transpose(1, 2).float() / 7 - 18.5

    def crop_starts(ix):
        ixt = torch.as_tensor(ix, device=dev)
        span = (L[ixt] - T + 1).clamp(min=1)
        return O[ixt] + (torch.rand(len(ix), device=dev) * span).long()

    net.train()
    for step in range(STEPS):
        clips = rng.choice(tr, B, p=prob)
        flat = np.repeat(clips, K)
        noise = rng.choice(tr, B * K)
        x = read(crop_starts(flat))
        nb = len(flat)
        rand = lambda: torch.rand(nb, 1, 1, device=dev)
        # Per-clip consistent EQ/gain (channel aug), random noise mix.
        eqc = F.interpolate(torch.randn(B, 1, 6, device=dev), size=80, mode='linear', align_corners=False).repeat_interleave(K, 0)
        gain = (torch.rand(B, 1, 1, device=dev) * 3 - 1.5).repeat_interleave(K, 0)
        x = x + eqc.transpose(1, 2) * .65 + gain
        x = torch.logaddexp(x, read(crop_starts(noise)) - rand() * 4 - 2 - 20 * (rand() > .4))
        # v2: story corruptions in the log-mel domain (hiss, crowd, smoke/water band-limit, crackle, cracks)
        lvl = x.mean((1, 2), keepdim=True)
        on = lambda p: (torch.rand(nb, 1, 1, device=dev) < p).float()
        tilt = -torch.rand(nb, 1, 1, device=dev) * 2 * torch.log1p(freq.float())[None, :, None] / math.log(81)
        x = torch.logaddexp(x, lvl - rand() * 6 + tilt + .3 * torch.randn_like(x) - 30 * (1 - on(.6)))
        x = torch.logaddexp(x, read(crop_starts(rng.choice(tr, nb))) - rand() * 3 - 1 - 30 * (1 - on(.4)))
        lo = (rand() * 12).long(); hi = 80 - (rand() * 25).long()
        band = ((freq[None, :, None] < lo) | (freq[None, :, None] >= hi)).float() * on(.6)
        x = x - band * (3 + rand() * 6)
        crack = (torch.rand(nb, 1, T, device=dev) < rand() * .05).float() * on(.6)
        x = torch.logaddexp(x, x.amax((1, 2), keepdim=True) - rand() * 3 + crack.log().clamp(min=-30))
        drop = ((t[None, None, :] - rand() * T).abs() < rand() * 10).float() * on(.3)
        x = x - drop * (2 + rand() * 6)
        x = front(x)
        x = x.masked_fill((freq[None, :, None] - rand() * 80).abs() < rand() * 6, 0)
        x = x.masked_fill((t - rand() * T).abs() < rand() * 25, 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v = net.crops(x)
        zc, zl = net.pool(v.float(), [K] * B)
        ct, lt = Yc[torch.as_tensor(clips, device=dev)], Yl[torch.as_tensor(clips, device=dev)]
        loss = .75 * F.cross_entropy(zc, ct, label_smoothing=.05) + .25 * F.cross_entropy(zl, lt, label_smoothing=.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            assert math.isfinite(loss.item())
            log(key, 'step', step + 1, 'loss', round(loss.item(), 4))
    path = R / f'{key}.safetensors'
    save_file(net.state_dict(), str(path))
    if which != 'all':
        va = np.flatnonzero(fold == int(which))
        net.eval()
        out = np.zeros((len(va), 17), 'f')
        with torch.inference_mode():
            for j, i in enumerate(va):
                last = max(length[i] - T, 0)
                st = offset[i] + np.unique(np.r_[np.arange(0, last, 250), last])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    v = net.crops(front(read(torch.tensor(st, device=dev))))
                zc, zl = net.pool(v.float(), [len(st)])
                out[j] = np.r_[zl[0].cpu().numpy(), zc[0].cpu().numpy()]
        np.savez(R / f'{key}.npz', ids=ids[va], logits=out)
        from sklearn.metrics import f1_score
        log(key, 'fold cat macroF1', round(f1_score(c[va], out[:, 5:].argmax(1), average='macro'), 4),
            'lang', round(f1_score(y[va], out[:, :5].argmax(1), average='macro'), 4))
    (R / f'{key}.json').write_text(json.dumps(dict(key=key, params=params, steps=STEPS, T=T, K=K, B=B, seed=seed,
                                                    seconds=time.perf_counter() - start)))


if __name__ == '__main__':
    main()
