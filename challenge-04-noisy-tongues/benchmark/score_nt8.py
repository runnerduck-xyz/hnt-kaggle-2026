"""Scorer for the NT8 whole-clip category screen, as pre-registered in comparisons.md.

Usage: python benchmark/score_nt8.py [folds, default 0,4] > benchmark/score_nt8.txt
Language is fixed to the S7c path. Compares NT8 alone with mil_42 alone, and the fixed blend
(S7c with the seed-42 Track B log-probabilities replaced by NT8 log-softmax) with S7c.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

FOLDS = [int(f) for f in (sys.argv[1] if len(sys.argv) > 1 else '0,4').split(',')]
TAU = 0.2
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
ycat = B.Y_CAT.argmax(1)
E = B.CATS.index('education')
SRC = ['entertainment', 'science_technology', 'news_politics']
NT8_CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
            'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
assert NT8_CATS == list(B.CATS)

mil = {s: ls(B._trackb('mil_{}_' + s + '.npz')[:, 5:], 1) for s in ('42', '44', '45')}
nt8 = np.full((len(ycat), 12), np.nan, 'f')
for k in FOLDS:
    d = np.load(B.ROOT / 'nt8' / f'nt8_{k}_42.npz')
    va = B.FOLD == k
    assert list(d['ids']) == list(B.F.Id[va])
    nt8[va] = ls(d['logits'], 1)
ix = np.flatnonzero(np.isin(B.FOLD, FOLDS))
assert np.isfinite(nt8[ix]).all()

base = c['dsp_aug12'] + c['tb_abs2']
s7 = ((base + (mil['42'] + mil['44'] + mil['45']) / 3) / 3 - TAU * pri['log_prior_category']).argmax(1)
ref = ((c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']).argmax(1)
assert np.array_equal(s7, ref), 'S7c reconstruction failed'
blend = np.where(np.isfinite(nt8), nt8, 0)
s8 = ((base + (blend + mil['44'] + mil['45']) / 3) / 3 - TAU * pri['log_prior_category']).argmax(1)


def sink(p, rows, tag):
    parts = [f'{n} {int(((ycat[rows] == B.CATS.index(n)) & (p[rows] == E)).sum())}/{int((ycat[rows] == B.CATS.index(n)).sum())}'
             for n in SRC]
    tot = int((np.isin(ycat[rows], [B.CATS.index(n) for n in SRC]) & (p[rows] == E)).sum())
    rec = ((ycat[rows] == E) & (p[rows] == E)).sum() / max((ycat[rows] == E).sum(), 1)
    print(f'  {tag:22s} into education: ' + ', '.join(parts) + f'; total {tot}; education recall {rec:.4f}')


def report(name, p):
    t = B.score(lang, p, ix)
    per = []
    for k in FOLDS:
        r = np.flatnonzero(B.FOLD == k)
        s = B.score(lang, p, r)
        per.append(f'fold {k} total {s[0]:.4f} cat {s[2]:.4f}')
    print(f'  {name:22s} pooled total {t[0]:.4f} lang {t[1]:.4f} cat {t[2]:.4f} | ' + ' | '.join(per))
    sink(p, ix, name)
    return t


print(f'Screen folds {FOLDS}: {len(ix)} held-out clips, language fixed to S7c path')
print('\n== alone (category head only, S7c language)')
report('mil_42', mil['42'].argmax(1))
report('nt8_42', np.nan_to_num(nt8, nan=-1e9).argmax(1))
print('\n== fixed blend vs S7c')
a = report('S7c', s7)
b = report('S7c with nt8 for mil_42', s8)
fold_gain = []
for k in FOLDS:
    r = np.flatnonzero(B.FOLD == k)
    fold_gain.append(B.score(lang, s8, r)[0] - B.score(lang, s7, r)[0])
print(f'  weighted gain per fold: ' + ', '.join(f'fold {k} {g:+.4f}' for k, g in zip(FOLDS, fold_gain))
      + f'; pooled {b[0] - a[0]:+.4f}; category changes {int((s8[ix] != s7[ix]).sum())}')

rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
groups = sorted(set(B.GROUP[np.isin(ycat, rare)]))
keep = ix[~np.isin(B.GROUP[ix], groups)]
labels = sorted(set(ycat[keep]))
f_a = f1_score(ycat[keep], s7[keep], labels=labels, average='macro', zero_division=0)
f_b = f1_score(ycat[keep], s8[keep], labels=labels, average='macro', zero_division=0)
print(f'\nSensitivity: without the {len(groups)} rare-category groups ({len(keep)} clips, {len(labels)} labels present): '
      f'category macro-F1 S7c {f_a:.4f} vs NT8 blend {f_b:.4f} ({f_b - f_a:+.4f})')

# paired group bootstrap on the screen folds only
sub = lambda p: p
rs = np.random.default_rng(0)
ug = np.unique(B.GROUP[ix])
gi = {g: ix[B.GROUP[ix] == g] for g in ug}
diffs = []
for _ in range(1000):
    pick = np.concatenate([gi[g] for g in rs.choice(ug, len(ug))])
    diffs.append(B.score(lang, s8, pick)[0] - B.score(lang, s7, pick)[0])
diffs = np.array(diffs)
print(f'Paired group bootstrap over screen-fold groups (1000 draws): mean {diffs.mean():+.4f} '
      f'[{np.percentile(diffs, 5):+.4f}, {np.percentile(diffs, 95):+.4f}] P(gain) {(diffs > 0).mean():.3f}')

ok = all(g > 0 for g in fold_gain) and (b[0] - a[0]) >= 0.010 and (f_b - f_a) > 0
print(f'\nGATE (both folds up, pooled >= +0.010, sensitivity category gain > 0): {"PASS - advance to folds 1-3" if ok else "FAIL - stop"}')
print('\nPer class (screen folds): truth n | pred S7c, NT8 blend')
for k, nme in enumerate(B.CATS):
    print(f'  {nme:20s} {int((ycat[ix] == k).sum()):5d} | {int((s7[ix] == k).sum()):5d} {int((s8[ix] == k).sum()):5d}')
