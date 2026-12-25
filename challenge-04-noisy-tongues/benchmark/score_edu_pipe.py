"""Education runner-up decoder screen (S7cE) vs exact S7c, grouped OOF, official multilabel scorer. Pre-registered in comparisons.md.
Usage: python benchmark/score_edu_pipe.py > benchmark/score_edu_pipe.txt
"""
import sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

TAU, CUT = 0.2, float(np.log(4 / 3))
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_s7c' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
s = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']
E = B.CATS.index('education')
ALLOW = [B.CATS.index(n) for n in ('news_politics', 'entertainment', 'science_technology')]
order = np.argsort(-s, 1)
top, run = order[:, 0], order[:, 1]
base = B.onehot(top, 12)
add = (top == E) & np.isin(run, ALLOW) & (s[np.arange(len(s)), E] - s[np.arange(len(s)), run] <= CUT)
new = base.copy()
new[np.flatnonzero(add), run[add]] = True
yc = B.Y_CAT.argmax(1)
print(f'cutoff ln(4/3) = {CUT:.5f}; clips with an added label: {int(add.sum())} of {len(s)} (top=education: {int((top == E).sum())})')
a, b = B.score(lang, base), B.score(lang, new)
print(f'S7c  total {a[0]:.4f} lang {a[1]:.4f} cat {a[2]:.4f}')
print(f'S7cE total {b[0]:.4f} lang {b[1]:.4f} cat {b[2]:.4f}')
fg = [B.score(lang, new, np.flatnonzero(B.FOLD == f))[0] - B.score(lang, base, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
m, lo, hi, pr = B.paired((lang, base), (lang, new))
rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
rg = sorted(set(B.GROUP[np.isin(yc, rare)]))
keep = np.flatnonzero(~np.isin(B.GROUP, rg))
dr = B.score(lang, new, keep)[0] - B.score(lang, base, keep)[0]
print(f'pooled delta {b[0] - a[0]:+.4f}; folds ' + ' '.join(f'{g:+.4f}' for g in fg) + f' ({sum(g > 0 for g in fg)}/5 up)')
print(f'paired group bootstrap (1000 draws): {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P(gain>0) {pr:.3f}')
print(f'without the {len(rg)} rare-category groups: {dr:+.4f}')
print('added labels:')
for k in ALLOW:
    sel = add & (run == k)
    tp = int((sel & (yc == k)).sum()); fp = int((sel & (yc != k)).sum())
    print(f'  {B.CATS[k]:20s} added {int(sel.sum()):4d}  TP {tp:4d}  FP {fp:4d}  (FP true labels: education {int((sel & (yc == E)).sum())})')
ok = (b[0] - a[0]) >= .010 and pr >= .85 and sum(g > 0 for g in fg) >= 4 and dr > 0
print(f'GATE: {"PASS - package" if ok else "FAIL - stop"}')
