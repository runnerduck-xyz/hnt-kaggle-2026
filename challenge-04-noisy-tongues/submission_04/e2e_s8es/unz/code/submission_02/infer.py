"""Per-clip inference with all grouped_03 fold networks, clip MLPs and the
submission_01 full-data DSP MLPs. Writes raw per-model logits for every clip
in the given CSV so stacking variants can be assembled afterwards.

Usage: python infer.py <csv> <data_root> <out.npz>
Each clip is processed independently (no cross-clip statistics).
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'submission_01' / 'bundle'))
import os
from audio_model import *  # extract, XVector, model, LANG, CATS, N, T, front
from safetensors.torch import load_file
from scipy.special import softmax
import math

G3 = ROOT / 'grouped_03'
WD = Path(os.environ['SUB02_WEIGHTS']) if os.environ.get('SUB02_WEIGHTS') else None
# Device fallback (S7c-safe): CUDA when a usable device exists, else CPU. bf16 autocast only on GPUs
# with native bf16, otherwise fp32. On a native-bf16 CUDA GPU this is the same computation as S7c.
def _pick_device():
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            torch.zeros(1, device='cuda')
            try:
                amp = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                amp = torch.cuda.is_bf16_supported()
            return True, bool(amp)
    except Exception:
        pass
    return False, False
_cuda, AMP = _pick_device()
dev = torch.device('cuda' if _cuda else 'cpu')
print('infer device', dev, 'bf16 autocast', AMP, flush=True)

# ---- networks -------------------------------------------------------------
sys.path.insert(0, str(G3))


class SplitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        d = 1
        for k in [32, 64, 128, 192]:
            layers.extend([nn.Conv2d(d, k, 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(k), nn.SiLU(),
                           nn.Conv2d(k, k, 3, padding=1, bias=False), nn.BatchNorm2d(k), nn.SiLU()])
            d = k
        self.body = nn.Sequential(*layers)
        self.embed = nn.Sequential(nn.Linear(d, 384), nn.BatchNorm1d(384), nn.ReLU(), nn.Dropout(.3))
        self.l = nn.Linear(384, 5)

    def forward(self, x):
        z = self.body(x[:, None])
        v = self.embed(z.amax(dim=3).mean(dim=2))
        return self.l(v).float(), v.float()


tt = torch.arange(T, device=dev)
lag = tt[None, :] - tt[:, None]
ema = .05 * .95 ** lag.clamp(min=0) * (lag >= 0)
ema[0] = .95 ** tt


def front_arm(x, arm):
    if arm != 'pcen':
        return (x - .9 * x.mean(2, keepdim=True)) / 3
    p = torch.exp(x)
    background = p @ ema
    return 2 * ((p * (1e-6 + background).pow(-.98) + 2).sqrt() - math.sqrt(2)) - .5


def clip_head(width):
    return nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.45),
                         nn.Linear(256, 128), nn.GELU(), nn.Dropout(.25), nn.Linear(128, 12))


ARMS = ['logmel', 'pcen', 'cnn']
SEEDS = [42, 43]
nets = {}
for arm in ARMS:
    for f in range(5):
        for s in SEEDS:
            net = SplitCNN() if arm == 'cnn' else XVector()
            net.load_state_dict(load_file(str((WD or G3) / f'{arm}_{f}_{s}.safetensors')))
            nets[(arm, f, s)] = net.to(dev).eval().requires_grad_(False)
clips = {}
for arm in ['logmel', 'pcen']:
    for f in range(5):
        for s in SEEDS:
            st = load_file(str((WD or G3) / f'clip_{arm}_{f}_{s}.safetensors'))
            mean, scale = st.pop('mean'), st.pop('scale')
            h = clip_head(len(mean))
            h.load_state_dict(st)
            clips[(arm, f, s)] = (h.eval(), mean, scale)
dsps = []
W1 = WD or (ROOT / 'submission_01' / 'bundle' / 'weights')
for i in range(3):
    st = load_file(str(W1 / f'dsp{i}.safetensors'))
    mean, scale = st.pop('mean'), st.pop('scale')
    m = model(len(mean))
    m.load_state_dict(st)
    dsps.append((m.eval(), mean, scale))


def segments(m):
    starts = np.rint(np.linspace(0, len(m) - 200, 128)).astype(int)
    cs = np.vstack([np.zeros((1, 80), 'f'), m.cumsum(axis=0, dtype='f')])
    z = (cs[starts + 200] - cs[starts]) / 1400 - 18.5
    return np.vstack([z.mean(0), z.std(0), np.ptp(z, axis=0), np.percentile(z, [10, 50, 90], axis=0)]).ravel()


@torch.inference_mode()
def run_clip(item):
    mel_u8, desc = item
    if len(mel_u8) < T:
        mel_u8 = np.pad(mel_u8, ((0, T - len(mel_u8)), (0, 0)), mode='wrap')
    last = len(mel_u8) - T
    starts = np.unique(np.r_[np.arange(0, last, 100), last])
    win = torch.from_numpy(mel_u8[starts[:, None] + np.arange(T)]).to(dev).transpose(1, 2).float() / 7 - 18.5
    extra = np.r_[desc[:426], np.delete(desc[426:], 4), segments(mel_u8)].astype('f')
    assert extra.shape == (915,)
    out = {}
    xin = {arm: front_arm(win, arm) for arm in ARMS}
    for (arm, f, s), net in nets.items():
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=AMP):
            z, v = net(xin[arm])
        row = torch.cat([z, v], 1).float()
        lang = row[:, :5].mean(0).cpu().numpy()
        emb = torch.cat([row[:, 5:].mean(0), row[:, 5:].std(0, unbiased=False)]).cpu().numpy()
        out[('lang', arm, f, s)] = lang
        if arm != 'cnn':
            feat = np.r_[emb, extra, softmax(lang)].astype('f')
            h, mean, scale = clips[(arm, f, s)]
            zz = ((torch.from_numpy(feat) - mean) / scale).clamp(-6, 6)
            out[('cat', arm, f, s)] = h(zz[None])[0].numpy()
    d = torch.from_numpy(desc)
    out['dsp'] = torch.stack([m(((d - mean) / scale).clamp(-6, 6)[None])[0, N:] for m, mean, scale in dsps]).mean(0).numpy()
    return out


if __name__ == '__main__':
    csv_path, data_root, dest = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    with open(csv_path, encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp))
    keys = None
    ids, mats, ok = [], [], []
    with ThreadPoolExecutor(4) as pool:
        paths = [data_root / r['audio_path'] for r in rows]
        for k, (r, item) in enumerate(zip(rows, pool.map(lambda p: extract(p) if True else None, paths))):
            ids.append(r['Id'])
            if item is None:
                ok.append(False)
                mats.append(None)
                continue
            o = run_clip(item)
            if keys is None:
                keys = list(o.keys())
            mats.append(np.concatenate([np.atleast_1d(o[k2]) for k2 in keys]))
            ok.append(True)
            if k % 100 == 0:
                log('clip', k, len(rows))
    width = len(mats[ok.index(True)])
    M = np.stack([m if m is not None else np.full(width, np.nan, 'f') for m in mats])
    np.savez(dest, ids=np.array(ids), ok=np.array(ok), M=M, keys=np.array([str(k) for k in keys]))
    log('saved', dest, M.shape)
