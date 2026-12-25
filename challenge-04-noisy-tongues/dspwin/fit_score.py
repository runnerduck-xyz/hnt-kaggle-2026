"""CLAUDE_S7C_SCORE_PLAN.md item 3: matched residual-MLP category heads, existing DSP vs DSP + window descriptors.

Arms: DSP  = existing clean submission_01 DSP descriptor (aug_dsp/features.npz view 0, 436 dims)
      DSPW = DSP + dspwin descriptors (dspwin/train_feats.npz, 80 dims)
Identical for both arms: fold-local standardisation (training-fold mean/std, clip +-6), residual MLP
(Linear d->256; two blocks LayerNorm-GELU-Dropout .3-Linear 256->256 added to the input; LayerNorm-GELU-Linear 256->12),
seeds 42/43/44 averaged in log-probability, AdamW lr 1e-3 wd 1e-2, batch 128, 1500 steps, 100 warm-up then cosine,
category sqrt-inverse clip sampling, cross-entropy with label smoothing .05, clean views only, CPU, deterministic.
Fixed blend for both arms: argmax(0.75 x S7c category mean log-probability + 0.25 x head log-probability - 0.2 x log prior).
Language frozen to the S7c path. All five folds. Writes dspwin/oof_<arm>.npz and fold-local safetensors.

Usage: python dspwin/fit_score.py > dspwin/fit_score.txt
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file
from safetensors.torch import save_file
from sklearn.metrics import average_precision_score

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / 'benchmark'))
import bench as B  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.set_num_threads(4)
TAU, SEEDS, STEPS, WARM, BS = 0.2, (42, 43, 44), 1500, 100, 128
t0 = time.time()

d0 = np.load(B.ROOT / 'aug_dsp' / 'features.npz')
assert list(d0['ids']) == list(B.F.Id)
dw = np.load(R / 'train_feats.npz')
assert list(dw['ids']) == list(B.F.Id) and dw['ok'].all()
XS = {'DSP': d0['X'][:, 0].astype('f4'), 'DSPW': np.concatenate([d0['X'][:, 0], dw['X']], 1).astype('f4')}
yc = B.Y_CAT.argmax(1)


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(w), nn.GELU(), nn.Dropout(.3), nn.Linear(w, w))

    def forward(self, x):
        return x + self.f(x)


def net(d):
    return nn.Sequential(nn.Linear(d, 256), Block(256), Block(256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 12))


def fit(x, y, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = net(x.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARM) * .5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    p = np.bincount(y, minlength=12).astype(float)[y] ** -.5
    p /= p.sum()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    m.train()
    for _ in range(STEPS):
        ix = torch.from_numpy(rng.choice(len(y), BS, p=p))
        loss = F.cross_entropy(m(xt[ix]), yt[ix], label_smoothing=.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    return m.eval()


oof = {}
for arm, X in XS.items():
    out = np.zeros((len(yc), 12), 'f4')
    for f in range(5):
        tr, va = B.FOLD != f, B.FOLD == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        z = lambda a: np.clip((a - mu) / sd, -6, 6).astype('f4')
        lp = []
        for s in SEEDS:
            m = fit(z(X[tr]), yc[tr], s)
            with torch.no_grad():
                lp.append(F.log_softmax(m(torch.from_numpy(z(X[va]))), 1).numpy())
            st = {k: v.contiguous() for k, v in m.state_dict().items()}
            st['scaler_mean'] = torch.from_numpy(mu.astype('f4'))
            st['scaler_std'] = torch.from_numpy(sd.astype('f4'))
            save_file(st, str(R / f'{arm.lower()}_{f}_{s}.safetensors'))
        out[va] = np.mean(lp, 0)
        print(time.strftime('%H:%M:%S'), arm, 'fold', f, 'done', round(time.time() - t0, 1), flush=True)
    oof[arm] = out
    np.savez(R / f'oof_{arm.lower()}.npz', ids=B.F.Id.values, logp=out)

pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
base = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3
s7 = (base - TAU * pri['log_prior_category']).argmax(1)
preds = {'S7c': s7}
for arm in XS:
    preds[f'blend {arm}'] = (.75 * base + .25 * oof[arm] - TAU * pri['log_prior_category']).argmax(1)

E = B.CATS.index('education')
PRI = ['news_politics', 'entertainment', 'nonprofits_activism', 'sports', 'howto_style']
print('\n== heads alone (category macro-F1 union, S7c language) and fixed blends, all five folds')
for arm in XS:
    t = B.score(lang, oof[arm].argmax(1))
    print(f'  head {arm:5s} total {t[0]:.4f} cat {t[2]:.4f}')
for k, p in preds.items():
    t = B.score(lang, p)
    pf = [B.score(lang, p, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
    fe = int(((p == E) & (yc != E)).sum())
    print(f'  {k:11s} total {t[0]:.4f} cat {t[2]:.4f} | folds ' + ' '.join(f'{v:.4f}' for v in pf) + f' | false education {fe}')
print('\n== AP (one-vs-rest on blend scores, pooled OOF) for priority topics')
for k in ['S7c', 'blend DSP', 'blend DSPW']:
    sc = base if k == 'S7c' else .75 * base + .25 * oof[k.split()[1]]
    sc = sc - TAU * pri['log_prior_category']
    P = np.exp(sc - sc.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    print(f'  {k:11s} ' + ' '.join(f'{n[:12]} {average_precision_score(yc == B.CATS.index(n), P[:, B.CATS.index(n)]):.3f}' for n in PRI))

rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
rg = sorted(set(B.GROUP[np.isin(yc, rare)]))
keep = np.flatnonzero(~np.isin(B.GROUP, rg))
for a, b in [('blend DSPW', 'S7c'), ('blend DSPW', 'blend DSP'), ('blend DSP', 'S7c')]:
    pa, pb = preds[a], preds[b]
    fg = [B.score(lang, pa, np.flatnonzero(B.FOLD == f))[0] - B.score(lang, pb, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
    m, lo, hi, pr = B.paired((lang, pb), (lang, pa))
    dr = B.score(lang, pa, keep)[0] - B.score(lang, pb, keep)[0]
    lab = sorted(set(yc[keep]))
    from sklearn.metrics import f1_score
    fl = f1_score(yc[keep], pa[keep], labels=lab, average='macro', zero_division=0) - f1_score(yc[keep], pb[keep], labels=lab, average='macro', zero_division=0)
    print(f'\n{a} - {b}: pooled {B.score(lang, pa)[0] - B.score(lang, pb)[0]:+.4f}; folds ' + ' '.join(f'{g:+.4f}' for g in fg)
          + f' ({sum(g > 0 for g in fg)}/5 up); bootstrap {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P {pr:.3f}; '
          f'without {len(rg)} rare groups {dr:+.4f}; fixed-label category F1 without rare groups {fl:+.4f}; changes {int((pa != pb).sum())}')
d = B.score(lang, preds['blend DSPW'])[0] - B.score(lang, s7)[0]
m, lo, hi, pr = B.paired((lang, s7), (lang, preds['blend DSPW']))
fg = [B.score(lang, preds['blend DSPW'], np.flatnonzero(B.FOLD == f))[0] - B.score(lang, s7, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
ctrl = B.score(lang, preds['blend DSPW'])[0] - B.score(lang, preds['blend DSP'])[0]
ok = d >= .010 and pr >= .85 and sum(g > 0 for g in fg) >= 4 and (B.score(lang, preds['blend DSPW'], keep)[0] - B.score(lang, s7, keep)[0]) > 0 and ctrl > 0
print(f'\nGATE (DSPW blend vs S7c: +.010, P >= .85, >= 4 folds up, positive without rare groups; and beats DSP control): {"PASS" if ok else "FAIL"}')
print('seconds', round(time.time() - t0, 1))
