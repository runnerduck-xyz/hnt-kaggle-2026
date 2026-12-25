"""Wide Track B ensemble screen (pre-registered 09:52)."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmark'))
import bench as B  # noqa: E402
pri = load_file(str(ROOT / 'submission_02' / 'bundle_s7c' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - .2 * pri['log_prior_language']).argmax(1)
yc = B.Y_CAT.argmax(1)


def ld(p):
    z = np.zeros((len(yc), 17), 'f')
    for f in range(5):
        d = np.load(ROOT / p.format(f)); va = B.FOLD == f
        assert list(d['ids']) == list(B.F.Id[va]); z[va] = d['logits']
    return ls(z[:, 5:], 1)


V1 = ['trackb/mil_{}_42.npz', 'trackb/mil_{}_44.npz', 'trackb/mil_{}_45.npz']
EXTRA = ['trackb/conE0_{}_42.npz', 'trackb/conE1_{}_42.npz', 'trackb/milv2_{}_43.npz', 'trackb/milmm_{}_42.npz',
         'trackb/milaux_{}_42.npz', 'experiments/focal_trackb/milfocal_{}_42.npz']
tb3 = np.mean([ld(p) for p in V1], 0)
assert np.abs(tb3 - c['tb_x3']).max() < 1e-5
tb9 = np.mean([ld(p) for p in V1 + EXTRA], 0)
s7 = ((c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - .2 * pri['log_prior_category']).argmax(1)
w9 = ((c['dsp_aug12'] + tb9 + c['tb_abs2']) / 3 - .2 * pri['log_prior_category']).argmax(1)
a, b = B.score(lang, s7), B.score(lang, w9)
fg = [B.score(lang, w9, np.flatnonzero(B.FOLD == f))[0] - B.score(lang, s7, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
m, lo, hi, pr = B.paired((lang, s7), (lang, w9))
rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
rg = sorted(set(B.GROUP[np.isin(yc, rare)])); keep = np.flatnonzero(~np.isin(B.GROUP, rg))
dr = B.score(lang, w9, keep)[0] - B.score(lang, s7, keep)[0]
from sklearn.metrics import f1_score
lab = sorted(set(yc[keep]))
fl = f1_score(yc[keep], w9[keep], labels=lab, average='macro', zero_division=0) - f1_score(yc[keep], s7[keep], labels=lab, average='macro', zero_division=0)
print(f'S7c   total {a[0]:.4f} cat {a[2]:.4f}\nS7cW9 total {b[0]:.4f} cat {b[2]:.4f}')
print(f'pooled {b[0]-a[0]:+.4f}; folds ' + ' '.join(f'{g:+.4f}' for g in fg) + f' ({sum(g > 0 for g in fg)}/5); bootstrap {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P {pr:.3f}; '
      f'without {len(rg)} rare groups {dr:+.4f}; fixed-label cat F1 without rare groups {fl:+.4f}; changes {int((w9 != s7).sum())}')
ch = np.flatnonzero(w9 != s7); fix = ch[w9[ch] == yc[ch]]; brk = ch[s7[ch] == yc[ch]]
print(f'corrections {len(fix)} in {len(set(B.GROUP[fix]))} groups; regressions {len(brk)} in {len(set(B.GROUP[brk]))} groups')
print('per-class F1 S7c -> W9:', {B.CATS[k]: (round(x, 3), round(y, 3)) for k, x, y in zip(range(12), f1_score(yc, s7, average=None, labels=range(12)), f1_score(yc, w9, average=None, labels=range(12)))})
ok = b[0] - a[0] >= .010 and sum(g > 0 for g in fg) >= 4 and pr >= .85 and dr > 0
print('GATE', 'PASS' if ok else 'FAIL')
