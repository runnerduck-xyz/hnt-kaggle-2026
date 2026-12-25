"""Scorer for the language-primary Track B (milang) test, as pre-registered in comparisons.md.

Usage: python benchmark/score_milang.py > benchmark/score_milang.txt
Category is frozen to S7c. Language: S7c path vs mean(log_softmax(lang_stack), log_softmax(milang)) - 0.2 log prior.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file
from sklearn.metrics import f1_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

TAU = 0.2
L = ['ar', 'en', 'es', 'fr', 'zu']
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
yl = B.F.language.map(L.index).values
ml = B._trackb('milang_{}_42.npz')[:, :5]
s7l = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
newl = ((ls(c['lang_stack'], 1) + ls(ml, 1)) / 2 - TAU * pri['log_prior_language']).argmax(1)
mil = {s: ls(B._trackb('mil_{}_' + s + '.npz')[:, 5:], 1) for s in ('42', '44', '45')}
cat = ((c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']).argmax(1)


def langrep(name, p):
    f = f1_score(yl, p, average=None, labels=range(5), zero_division=0)
    print(f'  {name:26s} macro {f1_score(yl, p, average="macro"):.4f} | ' + ' '.join(f'{l} {v:.3f}' for l, v in zip(L, f))
          + f' | predicted es {int((p == 2).sum())} zu {int((p == 4).sum())}')


print('== language head alone (grouped OOF, 3113 clips)')
langrep('S7c language', s7l)
langrep('milang raw argmax', ml.argmax(1))
langrep('milang tau 0.2', (ls(ml, 1) - TAU * pri['log_prior_language']).argmax(1))
langrep('combined (pre-registered)', newl)
print('  combined confusion (rows truth ar en es fr zu):')
for row in confusion_matrix(yl, newl, labels=range(5)):
    print('   ', row)

a, b = B.score(s7l, cat), B.score(newl, cat)
print(f'\n== weighted, category frozen to S7c\n  S7c      total {a[0]:.4f} lang {a[1]:.4f} cat {a[2]:.4f}\n  combined total {b[0]:.4f} lang {b[1]:.4f} cat {b[2]:.4f}')
fg = []
for k in range(5):
    r = np.flatnonzero(B.FOLD == k)
    fg.append(B.score(newl, cat, r)[0] - B.score(s7l, cat, r)[0])
print('  per-fold gain: ' + ' '.join(f'{g:+.4f}' for g in fg) + f'; folds >= 0: {sum(g >= 0 for g in fg)}/5')
m, lo, hi, pr = B.paired((s7l, cat), (newl, cat))
print(f'  paired group bootstrap: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P(gain) {pr:.3f}; language changes {int((newl != s7l).sum())}')
rare_groups = sorted(set(B.GROUP[np.isin(yl, [2, 4])]))
drops = []
for g in rare_groups:
    r = np.flatnonzero(B.GROUP != g)
    drops.append(B.score(newl, cat, r)[0] - B.score(s7l, cat, r)[0])
print(f'  drop each es/zu group ({len(rare_groups)}): gains ' + ' '.join(f'{d:+.4f}' for d in drops) + f'; min {min(drops):+.4f}')
out = np.flatnonzero(~np.isin(B.GROUP, rare_groups))
og = B.score(newl, cat, out)[0] - B.score(s7l, cat, out)[0]
print(f'  outside all es/zu groups ({len(out)} clips): gain {og:+.4f}')
ok = (b[0] - a[0]) >= 0.010 and pr >= 0.85 and sum(g >= 0 for g in fg) >= 4 and min(drops) > 0 and og >= -0.002
print(f'\nGATE: {"PASS" if ok else "FAIL"}')
