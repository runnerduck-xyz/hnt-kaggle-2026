"""Phase 3 scorer, pre-registered in comparisons.md before any milmm score was seen.

1. Alone: milmm_*_42 vs mil_*_42 category macro-F1 (union metric), pooled and per fold.
2. Blend: S7 category plus milmm as a fourth equal member (mean of log-softmax), tau 0.2 with the
   bundle priors, language fixed to the S7 language path. Compared with S7 by weighted OOF and
   paired group bootstrap, plus group sensitivity for the rarest classes.

Usage: python benchmark/score_milmm.py > benchmark/score_milmm.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

TAU = 0.2
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
mil42 = ls(B._trackb('mil_{}_42.npz')[:, 5:], 1)
milmm = ls(B._trackb('milmm_{}_42.npz')[:, 5:], 1)
ycat = B.Y_CAT.argmax(1)

print('== 1. alone, seed 42 (category macro-F1, union metric)')
for name, z in [('mil_42 (attention)', mil42), ('milmm_42 (mean+max)', milmm)]:
    pf = [B.score(lang, z.argmax(1), np.flatnonzero(B.FOLD == f))[2] for f in range(5)]
    print(f'  {name:22s} pooled {B.score(lang, z.argmax(1))[2]:.4f}  folds ' + ' '.join(f'{v:.4f}' for v in pf))

s7 = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']
s7mm = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2'] + milmm) / 4 - TAU * pri['log_prior_category']
A, Bc = (lang, s7.argmax(1)), (lang, s7mm.argmax(1))
print('\n== 2. blend (language fixed to S7 path)')
for name, cand in [('S7', A), ('S7 + milmm (4 equal)', Bc)]:
    t = B.score(*cand)
    pf = [B.score(*cand, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
    print(f'  {name:22s} total {t[0]:.4f} lang {t[1]:.4f} cat {t[2]:.4f}  folds ' + ' '.join(f'{v:.4f}' for v in pf))
m, lo, hi, p = B.paired(A, Bc)
print(f'  paired group bootstrap (S7+milmm minus S7): {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P={p:.3f}')
print(f'  category changes vs S7: {int((Bc[1] != A[1]).sum())} of {len(ycat)} clips')
pred_a, pred_b = np.bincount(A[1], minlength=12), np.bincount(Bc[1], minlength=12)
print('  per class: truth n, S7 pred, S7+mm pred, S7 F1, S7+mm F1')
for k, n in enumerate(B.CATS):
    def f1(p):
        t, q = ycat == k, p == k
        tp = (t & q).sum()
        return 2 * tp / max(t.sum() + q.sum(), 1)
    print(f'    {n:20s} {int((ycat == k).sum()):5d} {pred_a[k]:5d} {pred_b[k]:5d}  {f1(A[1]):.3f} {f1(Bc[1]):.3f}')
rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
groups = sorted(set(B.GROUP[np.isin(ycat, rare)]))
ix = np.flatnonzero(~np.isin(B.GROUP, groups))
print(f'  without the {len(groups)} groups of the four rarest classes: '
      f'{B.score(*A, ix)[0]:.4f} -> {B.score(*Bc, ix)[0]:.4f} ({B.score(*Bc, ix)[0] - B.score(*A, ix)[0]:+.4f})')
