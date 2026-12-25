"""Source-invariance screen for Track B (pre-registered in comparisons.md, 2026-12-19 ~06:10).

Variants on the unchanged Track B recipe (trackb.py, mil_<fold>_42):
  A  trackb.py logic unchanged (re-run under a new key; noise reference against mil_<fold>_42)
  B  A with per-clip CMVN in place of the per-crop 0.9-mean front end
  C  B plus a gradient-reversal head that predicts the training proxy group
     (grouped_01 'group', training clips only; groups with >= 2 training clips,
     others ignored). Head is off (lambda 0) for the first 2000 steps, ramps to
     0.1 over steps 2000-3000, then stays at 0.1. The head trains throughout on
     the reversed features so its accuracy shows how much group information the
     encoder carries. It is not saved and not used at inference.

Identical seeds, batches, crops, noise and augmentation across A/B/C: the group head
is initialised under a forked RNG, and CMVN consumes no random numbers.

Usage: python trackb/trackb_src.py <A|B|C> <fold> [seed]
Writes trackb/src<V>_<fold>_<seed>.{safetensors,npz,json}. The npz holds held-out
logits (17 = 5 language + 12 category) and clip embeddings for held-out and
training clips (for a group-identity probe).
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
sys.path.insert(0, str(R))
from milnet import MIL, front, T, K, B  # noqa: E402  (verbatim copy of trackb.py's network)

G1, G2 = ROOT / 'grouped_01', ROOT / 'grouped_02'
assert 'No test leakage' in (ROOT / 'RULES_GUARD.md').read_text(encoding='utf-8')
assert hashlib.sha256((G1 / 'folds.csv').read_bytes()).hexdigest() == 'b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab'
rows = list(csv.DictReader((G1 / 'folds.csv').open()))
ids = np.array([r['Id'] for r in rows])
fold = np.array([int(r['fold']) for r in rows])
grp = np.array([int(r['group']) for r in rows])
LANG = 'ar en es fr zu'.split()
CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
        'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
y = np.array([LANG.index(r['language']) for r in rows])
c = np.array([CATS.index(r['categories']) for r in rows])
n = len(ids)
dev = 'cuda'
torch.backends.cudnn.benchmark = False
start = time.perf_counter()
STEPS = int(os.environ.get('TRACKB_STEPS', 6000))
WARM_ADV, RAMP_END, LAM = 2000, 3000, 0.1


def log(*a):
    print(time.strftime('%H:%M:%S'), round(time.perf_counter() - start, 1), *a, flush=True)


length = np.load(G2 / 'lengths.npy')
assert np.array_equal(np.load(G2 / 'net.npz')['ids'], ids)
offset = np.cumsum(np.r_[0, length[:-1]])


def cmvn(x, sizes):
    """Per-clip CMVN: mean and std per mel bin over every frame of every crop of the clip."""
    out = []
    for part in x.split(sizes):
        mu = part.mean((0, 2), keepdim=True)
        sd = part.std((0, 2), keepdim=True).clamp_min(1e-2)
        out.append((part - mu) / sd)
    return torch.cat(out)


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def pool_u(net, v, sizes):
    """MIL.pool, also returning the (dropped-out) clip vector u that feeds the heads."""
    out = []
    for part in v.split(sizes):
        a = net.clipatt(part).softmax(0)
        m = (a * part).sum(0)
        s = ((a * part.square()).sum(0) - m.square()).clamp_min(1e-5).sqrt()
        out.append(torch.cat([m, s]))
    u = net.drop(torch.stack(out))
    return net.cat(u), net.lang(u), u


def main():
    variant, which = sys.argv[1], int(sys.argv[2])
    assert variant in 'ABC' and len(variant) == 1
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    key = f'src{variant}_{which}_{seed}'
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = np.memmap(G2 / 'mel.bin', mode='c', dtype='uint8').reshape(-1, 80)
    audio = torch.from_numpy(cache).to(dev)
    del cache
    t = torch.arange(T, device=dev)
    freq = torch.arange(80, device=dev)
    L = torch.tensor(length, device=dev)
    O = torch.tensor(offset, device=dev)
    tr = np.flatnonzero(fold != which)
    counts = np.bincount(c[tr], minlength=12)
    prob = (counts.astype(float) ** -.5)[c[tr]]
    prob /= prob.sum()
    net = MIL().to(dev)
    params = sum(p.numel() for p in net.parameters())
    # group classes: training-fold groups with >= 2 training clips
    gs = {g: k for g, k in zip(*np.unique(grp[tr], return_counts=True))}
    keep = sorted(g for g, k in gs.items() if k >= 2)
    gmap = {g: i for i, g in enumerate(keep)}
    gl = np.array([gmap.get(g, -100) for g in grp])
    head = None
    if variant == 'C':
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed + 1000)
            head = nn.Sequential(nn.Linear(768, 128), nn.ReLU(), nn.Linear(128, len(keep))).to(dev)
    log(key, 'params', params, 'steps', STEPS, 'group classes', len(keep), 'clips with group label', int((gl[tr] >= 0).sum()), 'of', len(tr))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.03)
    warm = 500
    lr_fn = lambda s: min(1, (s + 1) / warm) * (.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS))) + 1e-3
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    hopt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=.03) if head is not None else None
    Yc = torch.tensor(c, device=dev)
    Yl = torch.tensor(y, device=dev)
    Yg = torch.tensor(gl, device=dev)

    def read(st):
        return audio[st[:, None] + t].transpose(1, 2).float() / 7 - 18.5

    def crop_starts(ix):
        ixt = torch.as_tensor(ix, device=dev)
        span = (L[ixt] - T + 1).clamp(min=1)
        return O[ixt] + (torch.rand(len(ix), device=dev) * span).long()

    def fe(x, sizes):
        return front(x) if variant == 'A' else cmvn(x, sizes)

    hist = []
    gacc, gn = 0, 0
    net.train()
    for step in range(STEPS):
        clips = rng.choice(tr, B, p=prob)
        flat = np.repeat(clips, K)
        noise = rng.choice(tr, B * K)
        x = read(crop_starts(flat))
        nb = len(flat)
        rand = lambda: torch.rand(nb, 1, 1, device=dev)
        eqc = F.interpolate(torch.randn(B, 1, 6, device=dev), size=80, mode='linear', align_corners=False).repeat_interleave(K, 0)
        gain = (torch.rand(B, 1, 1, device=dev) * 3 - 1.5).repeat_interleave(K, 0)
        x = x + eqc.transpose(1, 2) * .65 + gain
        x = torch.logaddexp(x, read(crop_starts(noise)) - rand() * 4 - 2 - 20 * (rand() > .4))
        x = fe(x, [K] * B)
        x = x.masked_fill((freq[None, :, None] - rand() * 80).abs() < rand() * 6, 0)
        x = x.masked_fill((t - rand() * T).abs() < rand() * 25, 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v = net.crops(x)
        zc, zl, u = pool_u(net, v.float(), [K] * B)
        cl = torch.as_tensor(clips, device=dev)
        loss = .75 * F.cross_entropy(zc, Yc[cl], label_smoothing=.05) + .25 * F.cross_entropy(zl, Yl[cl], label_smoothing=.05)
        if head is not None:
            lam = 0.0 if step < WARM_ADV else LAM * min(1.0, (step - WARM_ADV) / (RAMP_END - WARM_ADV))
            zg = head(GRL.apply(u, lam))
            yg = Yg[cl]
            if (yg >= 0).any():
                gloss = F.cross_entropy(zg, yg, ignore_index=-100)
                loss = loss + gloss
                ok = yg >= 0
                gacc += (zg.argmax(1)[ok] == yg[ok]).sum().item()
                gn += ok.sum().item()
            hopt.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if head is not None:
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            hopt.step()
        if (step + 1) % 500 == 0:
            assert math.isfinite(loss.item())
            extra = {}
            if head is not None:
                extra = dict(lam=round(lam, 3), group_acc=round(gacc / max(gn, 1), 4))
                hist.append(dict(step=step + 1, **extra))
                gacc, gn = 0, 0
            log(key, 'step', step + 1, 'loss', round(loss.item(), 4), *(f'{k} {v}' for k, v in extra.items()))
    save_file(net.state_dict(), str(R / f'{key}.safetensors'))

    va = np.flatnonzero(fold == which)
    if os.environ.get('SRC_SMOKE'):  # plumbing test only: few clips, outputs under a smoke key
        va, tr = va[:16], tr[:16]
        key = 'smoke_' + key
    net.eval()

    def embed(ix):
        lo, uu = np.zeros((len(ix), 17), 'f'), np.zeros((len(ix), 768), 'f')
        with torch.inference_mode():
            for j, i in enumerate(ix):
                last = max(length[i] - T, 0)
                st = offset[i] + np.unique(np.r_[np.arange(0, last, 250), last])
                x = read(torch.tensor(st, device=dev))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    v = net.crops(fe(x, [len(st)]))
                zc, zl, u = pool_u(net, v.float(), [len(st)])
                lo[j] = np.r_[zl[0].cpu().numpy(), zc[0].cpu().numpy()]
                uu[j] = u[0].cpu().numpy()
        return lo, uu

    out, u_va = embed(va)
    # group-identity probe sample: fixed 800 training clips (same draw for A/B/C of a fold)
    tr = np.sort(np.random.default_rng(1000 + which).choice(tr, min(800, len(tr)), replace=False))
    _, u_tr = embed(tr)
    np.savez(R / f'{key}.npz', ids=ids[va], logits=out, u_va=u_va, ids_tr=ids[tr], u_tr=u_tr)
    from sklearn.metrics import f1_score
    log(key, 'fold cat macroF1', round(f1_score(c[va], out[:, 5:].argmax(1), average='macro'), 4),
        'lang', round(f1_score(y[va], out[:, :5].argmax(1), average='macro'), 4))
    (R / f'{key}.json').write_text(json.dumps(dict(key=key, variant=variant, fold=which, params=params, steps=STEPS,
                                                    T=T, K=K, B=B, seed=seed, group_classes=len(keep),
                                                    adv=dict(warm=WARM_ADV, ramp_end=RAMP_END, lam=LAM) if variant == 'C' else None,
                                                    group_head_history=hist, seconds=time.perf_counter() - start)))


if __name__ == '__main__':
    main()
