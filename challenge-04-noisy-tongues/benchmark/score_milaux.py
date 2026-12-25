"""Scorer for the auxiliary education-separation head (milaux), as pre-registered in comparisons.md.

Usage: python benchmark/score_milaux.py > benchmark/score_milaux.txt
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
ycat = B.Y_CAT.argmax(1)
E = B.CATS.index('education')
SRC = ['entertainment', 'science_technology', 'news_politics']
mil = {s: ls(B._trackb('mil_{}_' + s + '.npz')[:, 5:], 1) for s in ('42', '44', '45')}
aux42 = ls(B._trackb('milaux_{}_42.npz')[:, 5:], 1)


def sink(p, tag):
    parts = []
    for n in SRC:
        k = B.CATS.index(n)
        parts.append(f'{n} {int(((ycat == k) & (p == E)).sum())}/{int((ycat == k).sum())}')
    tot = int((np.isin(ycat, [B.CATS.index(n) for n in SRC]) & (p == E)).sum())
    rec = ((ycat == E) & (p == E)).sum() / (ycat == E).sum()
    print(f'  {tag:20s} into education: ' + ', '.join(parts) + f'; total {tot}; education recall {rec:.4f}')


print('== alone, seed 42 (category macro-F1, union metric)')
for name, z in [('mil_42', mil['42']), ('milaux_42', aux42)]:
    pf = [B.score(lang, z.argmax(1), np.flatnonzero(B.FOLD == f))[2] for f in range(5)]
    print(f'  {name:12s} pooled {B.score(lang, z.argmax(1))[2]:.4f}  folds ' + ' '.join(f'{v:.4f}' for v in pf))
    sink(z.argmax(1), name)

base = c['dsp_aug12'] + c['tb_abs2']
s7 = ((base + (mil['42'] + mil['44'] + mil['45']) / 3) / 3 - TAU * pri['log_prior_category']).argmax(1)
s7a = ((base + (aux42 + mil['44'] + mil['45']) / 3) / 3 - TAU * pri['log_prior_category']).argmax(1)
ref = ((c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']).argmax(1)
print('\nS7c reconstruction check: tb_x3 equals mean of mil 42/44/45 predictions:', bool(np.array_equal(s7, ref)))

print('\n== fixed blend vs S7c (language fixed to S7 path)')
for name, p in [('S7c', s7), ('S7c with milaux_42', s7a)]:
    t = B.score(lang, p)
    pf = [B.score(lang, p, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
    print(f'  {name:20s} total {t[0]:.4f} lang {t[1]:.4f} cat {t[2]:.4f}  folds ' + ' '.join(f'{v:.4f}' for v in pf))
    sink(p, name)
m, lo, hi, pr = B.paired((lang, s7), (lang, s7a))
print(f'  paired group bootstrap (aux - S7c): {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P={pr:.3f}; category changes {int((s7a != s7).sum())}')
rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
groups = sorted(set(B.GROUP[np.isin(ycat, rare)]))
ix = np.flatnonzero(~np.isin(B.GROUP, groups))
print(f'  without the {len(groups)} rarest-class groups: {B.score(lang, s7, ix)[0]:.4f} -> {B.score(lang, s7a, ix)[0]:.4f} '
      f'({B.score(lang, s7a, ix)[0] - B.score(lang, s7, ix)[0]:+.4f})')
print('  per class: truth n | pred S7c, aux | F1 S7c, aux')
for k, n in enumerate(B.CATS):
    def f1(p):
        t, q = ycat == k, p == k
        return 2 * (t & q).sum() / max(t.sum() + q.sum(), 1)
    print(f'    {n:20s} {int((ycat == k).sum()):5d} | {int((s7 == k).sum()):5d} {int((s7a == k).sum()):5d} | {f1(s7):.3f} {f1(s7a):.3f}')
