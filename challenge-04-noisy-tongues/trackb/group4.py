"""Group-of-four test-time pooling screen for the Track B branches (pre-registered in comparisons.md).

For each fold's held-out clips and each Track B member, encode every crop of the existing deterministic grid once,
(a) reproduce the saved all-crop attention pool, (b) pool consecutive groups of four crops and average raw
category logits across groups. Writes trackb/g4_<key>.npz with ids, all (17 cols, all-crop) and g4 (17 cols;
language from the all-crop path, category from groups).
Usage: python trackb/group4.py
"""
import csv, hashlib, os, sys, time
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

R = Path(__file__).resolve().parent
ROOT = R.parent
sys.path.insert(0, str(R))
from milnet import MIL, front, front_abs, T  # noqa: E402

assert hashlib.sha256((ROOT / 'grouped_01' / 'folds.csv').read_bytes()).hexdigest() == 'b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab'
rows = list(csv.DictReader((ROOT / 'grouped_01' / 'folds.csv').open()))
ids = np.array([r['Id'] for r in rows]); fold = np.array([int(r['fold']) for r in rows])
G2 = ROOT / 'grouped_02'
length = np.load(G2 / 'lengths.npy'); offset = np.cumsum(np.r_[0, length[:-1]])
assert np.array_equal(np.load(G2 / 'net.npz')['ids'], ids)
dev = 'cuda'
torch.backends.cudnn.benchmark = False
audio = torch.from_numpy(np.memmap(G2 / 'mel.bin', mode='c', dtype='uint8').reshape(-1, 80)).to(dev)
t = torch.arange(T, device=dev)
t0 = time.time()


def read(st):
    return audio[st[:, None] + t].transpose(1, 2).float() / 7 - 18.5


def groups(n):
    if n < 4:
        return [[i % n for i in range(4)]]
    g = [list(range(s, s + 4)) for s in range(0, n - 3, 4)]
    if n % 4:
        g.append(list(range(n - 4, n)))
    return g


for key, inch, fr in [(f'mil_{{}}_{s}', 80, front) for s in (42, 44, 45)] + [(f'milabs_{{}}_{s}', 160, front_abs) for s in (42, 44)]:
    for f in range(5):
        k = key.format(f)
        net = MIL(inch).to(dev)
        net.load_state_dict(load_file(str(R / f'{k}.safetensors'), device=dev))
        net.eval()
        va = np.flatnonzero(fold == f)
        out_all = np.zeros((len(va), 17), 'f'); out_g4 = np.zeros((len(va), 17), 'f')
        with torch.inference_mode():
            for j, i in enumerate(va):
                last = max(length[i] - T, 0)
                st = offset[i] + np.unique(np.r_[np.arange(0, last, 250), last])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    v = net.crops(fr(read(torch.tensor(st, device=dev))))
                v = v.float()
                zc, zl = net.pool(v, [len(st)])
                out_all[j] = np.r_[zl[0].cpu().numpy(), zc[0].cpu().numpy()]
                gs = groups(len(st))
                zg, _ = net.pool(v[torch.tensor(sum(gs, []), device=dev)], [4] * len(gs))
                out_g4[j] = np.r_[zl[0].cpu().numpy(), zg.mean(0).cpu().numpy()]
        saved = np.load(R / f'{k}.npz')
        assert list(saved['ids']) == list(ids[va])
        d = np.abs(saved['logits'] - out_all).max()
        agree = (saved['logits'][:, 5:].argmax(1) == out_all[:, 5:].argmax(1)).mean()
        np.savez(R / f'g4_{k}.npz', ids=ids[va], all=out_all, g4=out_g4)
        print(time.strftime('%H:%M:%S'), k, 'reproduce max|diff|', float(d), 'category argmax agreement', round(float(agree), 4),
              'bit-equal', bool(np.array_equal(saved['logits'], out_all)), round(time.time() - t0, 1), flush=True)
print('done', round(time.time() - t0, 1))
