"""NT8: category-only whole-clip CNN + BiGRU, trained from scratch (spec: CLAUDE_NEXT_PHASE.md, "Active run - NT8").

Input: the Track B 80-bin log-mel cache (grouped_02/mel.bin, 50 frames/s, natural-log power), same
frontend as Track B. Each clip is split into ordered 4 s windows (200 frames) at 2 s stride (100 frames),
tail window included, short clips right-padded. A 2-D CNN (4 blocks: 3x3 conv, BN, ReLU, 2x2 max pool;
widths 32/64/96/128) is mean-pooled per window; a BiGRU (64 per direction) runs over the ordered window
vectors; valid outputs are mean-pooled; a linear head gives 12 category logits.

Training: seed 42, AdamW lr 1e-3 wd 0.01, 8 clips per batch, 200 warmup steps then cosine decay,
2000 updates, cross-entropy. Sampling: uniform category, then uniform proxy group within category, then
uniform clip. Up to 16 evenly spaced windows per training clip. Training-only per-clip gain +-3 dB and a
linear EQ tilt +-3 dB across the mel bands. Held-out clips clean, all windows, fixed final checkpoint.
Only competition training clips and labels (grouped_01/folds.csv).

Usage: python nt8/nt8.py <fold|all> [seed]
Writes nt8/nt8_<fold>_<seed>.safetensors and, for a fold, held-out category logits nt8/nt8_<fold>_<seed>.npz.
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
group = np.array([r['group'] for r in rows])
CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
        'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
c = np.array([CATS.index(r['categories']) for r in rows])
n = len(ids)
dev = 'cuda'
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
start = time.perf_counter()

WIN, HOP, MAXW, B = 200, 100, 16, 8
STEPS = int(os.environ.get('NT8_STEPS', 2000))
WARM = 200
DB = math.log(10) / 10  # 1 dB in natural-log power units


def log(*a):
    print(time.strftime('%H:%M:%S'), round(time.perf_counter() - start, 1), *a, flush=True)


length = np.load(G2 / 'lengths.npy')
assert np.array_equal(np.load(G2 / 'net.npz')['ids'], ids)
offset = np.cumsum(np.r_[0, length[:-1]])


def window_starts(i):
    last = max(int(length[i]) - WIN, 0)
    return np.unique(np.r_[np.arange(0, last + 1, HOP), last])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers, cin = [], 1
        for w in (32, 64, 96, 128):
            layers += [nn.Conv2d(cin, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
            cin = w
        self.cnn = nn.Sequential(*layers)
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, 12)

    def forward(self, x, counts):  # x: (sum counts, 80, WIN); counts: windows per clip, in order
        v = self.cnn(x[:, None]).mean((2, 3))  # (sum counts, 128)
        parts = v.split(counts)
        seq = nn.utils.rnn.pad_sequence(parts, batch_first=True)
        lens = torch.tensor(counts)
        packed = nn.utils.rnn.pack_padded_sequence(seq, lens, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)  # pads are zero
        pooled = out.sum(1) / lens.to(out.device, out.dtype)[:, None]
        return self.head(pooled)


def front(x):  # Track B frontend
    return (x - .9 * x.mean(2, keepdim=True)) / 3


def main():
    which = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    key = f'nt8_{which}_{seed}'
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = np.memmap(G2 / 'mel.bin', mode='c', dtype='uint8').reshape(-1, 80)
    audio = torch.from_numpy(cache).to(dev)
    del cache
    t = torch.arange(WIN, device=dev)
    ramp = torch.linspace(-1, 1, 80, device=dev)

    def read(i, starts):  # (len(starts), 80, WIN), right-padded with the cache floor
        st = torch.as_tensor(starts, device=dev)[:, None] + t
        valid = st < int(length[i])
        frames = audio[int(offset[i]) + st.clamp(max=int(length[i]) - 1)].float() / 7 - 18.5
        frames = torch.where(valid[..., None], frames, torch.full_like(frames, -18.5))
        return frames.transpose(1, 2)

    tr = np.arange(n) if which == 'all' else np.flatnonzero(fold != int(which))
    by_cat = {}
    for k in sorted(set(c[tr])):
        cat_ix = tr[c[tr] == k]
        by_cat[k] = [cat_ix[group[cat_ix] == g] for g in sorted(set(group[cat_ix]))]
    cats = sorted(by_cat)
    train_windows = {}
    for i in tr:
        st = window_starts(i)
        if len(st) > MAXW:
            st = st[np.unique(np.round(np.linspace(0, len(st) - 1, MAXW)).astype(int))]
        train_windows[i] = st

    net = Net().to(dev)
    params = sum(p.numel() for p in net.parameters())
    log(key, 'params', params, 'steps', STEPS, 'train clips', len(tr), 'categories', len(cats))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / WARM) * .5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    Yc = torch.tensor(c, device=dev)
    net.train()
    for step in range(STEPS):
        clips = []
        for _ in range(B):
            groups = by_cat[cats[rng.integers(len(cats))]]
            members = groups[rng.integers(len(groups))]
            clips.append(int(members[rng.integers(len(members))]))
        xs, counts = [], []
        for i in clips:
            x = read(i, train_windows[i])
            gain = (rng.uniform(-3, 3)) * DB
            tilt = (rng.uniform(-3, 3)) * DB
            x = x + gain + tilt * ramp[None, :, None]
            xs.append(front(x))
            counts.append(len(train_windows[i]))
        z = net(torch.cat(xs), counts)
        loss = F.cross_entropy(z, Yc[torch.as_tensor(clips, device=dev)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 250 == 0:
            assert math.isfinite(loss.item())
            log(key, 'step', step + 1, 'loss', round(loss.item(), 4), 'lr', round(sched.get_last_lr()[0], 6))
    save_file(net.state_dict(), str(R / f'{key}.safetensors'))
    if which != 'all':
        va = np.flatnonzero(fold == int(which))
        net.eval()
        out = np.zeros((len(va), 12), 'f')
        with torch.inference_mode():
            for j, i in enumerate(va):
                st = window_starts(i)
                out[j] = net(front(read(i, st)), [len(st)])[0].cpu().numpy()
        np.savez(R / f'{key}.npz', ids=ids[va], logits=out)
        from sklearn.metrics import f1_score
        log(key, 'fold cat macroF1', round(f1_score(c[va], out.argmax(1), average='macro'), 4))
    (R / f'{key}.json').write_text(json.dumps(dict(key=key, params=params, steps=STEPS, win=WIN, hop=HOP, maxw=MAXW,
                                                    B=B, seed=seed, seconds=time.perf_counter() - start)))


if __name__ == '__main__':
    main()
