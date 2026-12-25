"""S7L: language-conditioned category logit adjustment, nested grouped CV (pre-registered in comparisons.md).

cat = mean log-softmax(S7 members) - tau * log p~(cat | predicted language)
p~(c | l) = (n_cl + M * p(c)) / (n_l + M), counts from training folds only.

Usage: python benchmark/cond_prior.py > benchmark/cond_prior.txt
"""
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

M = 10.0
TAUS = [0, .1, .2, .3, .4, .5]
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - .2 * pri['log_prior_language']).argmax(1)       # S7 language path
base = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3
ycat, ylang = B.Y_CAT.argmax(1), B.Y_LANG
nL, nC = len(B.LANG), len(B.CATS)


def priors(train_ix, conditional):
    """(nL, nC) matrix of log priors from training rows (true labels)."""
    g = (np.bincount(ycat[train_ix], minlength=nC) + 1) / (len(train_ix) + nC)
    if not conditional:
        return np.tile(np.log(g), (nL, 1))
    out = np.zeros((nL, nC))
    for l in range(nL):
        r = train_ix[ylang[train_ix] == l]
        out[l] = np.log((np.bincount(ycat[r], minlength=nC) + M * g) / (len(r) + M))
    return out


def predict(ix, logp, tau):
    return (base[ix] - tau * logp[lang[ix]]).argmax(1)


def nested(conditional):
    pred, chosen = np.zeros(len(ycat), int), []
    for k in range(5):
        inner = [j for j in range(5) if j != k]
        best = None
        for tau in TAUS:
            sc = []
            for j in inner:
                tr = np.flatnonzero(~np.isin(B.FOLD, [k, j]))
                ev = np.flatnonzero(B.FOLD == j)
                p = np.zeros(len(ycat), int)
                p[ev] = predict(ev, priors(tr, conditional), tau)
                sc.append(B.score(lang, p, ev)[0])
            m = np.mean(sc)
            if best is None or m > best[0]:
                best = (m, tau)
        chosen.append(best[1])
        ev = np.flatnonzero(B.FOLD == k)
        pred[ev] = predict(ev, priors(np.flatnonzero(B.FOLD != k), conditional), best[1])
    return pred, chosen


s7 = (base - .2 * pri['log_prior_category']).argmax(1)
ctlB, tauB = nested(False)
s7l, tauL = nested(True)
cands = {'S7 (shipped)': s7, 'B nested global': ctlB, 'S7L nested cond': s7l}
print('chosen tau per outer fold: global', tauB, ' conditional', tauL)
print(f'\n{"cand":18s} {"total":>7s} {"lang":>7s} {"cat":>7s}  per-fold totals')
for k, p in cands.items():
    t = B.score(lang, p)
    pf = [B.score(lang, p, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
    print(f'{k:18s} {t[0]:7.4f} {t[1]:7.4f} {t[2]:7.4f}  ' + ' '.join(f'{v:.4f}' for v in pf))
for ref in ['S7 (shipped)', 'B nested global']:
    m, lo, hi, p = B.paired((lang, cands[ref]), (lang, s7l))
    print(f'paired S7L - {ref}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P={p:.3f}')
print(f'category changes S7L vs S7: {int((s7l != s7).sum())}')

print('\nper class: truth n | pred S7, S7L | F1 S7, S7L')
for k, n in enumerate(B.CATS):
    def f1(p):
        t, q = ycat == k, p == k
        return 2 * (t & q).sum() / max(t.sum() + q.sum(), 1)
    print(f'  {n:20s} {int((ycat == k).sum()):5d} | {int((s7 == k).sum()):5d} {int((s7l == k).sum()):5d} | {f1(s7):.3f} {f1(s7l):.3f}')

print('\ncategory F1 by true language: S7 -> S7L')
for l in ['ar', 'en', 'fr']:
    ix = np.flatnonzero(ylang == B.LANG.index(l))
    print(f'  {l}: {B.score(lang, s7, ix)[2]:.4f} -> {B.score(lang, s7l, ix)[2]:.4f}')

print('\nsensitivity (weighted S7 -> S7L)')
rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
for name, groups in [('without 29 rarest-class groups', set(B.GROUP[np.isin(ycat, rare)])),
                     ('without zu groups', set(B.GROUP[ylang == B.LANG.index('zu')])),
                     ('without both', set(B.GROUP[np.isin(ycat, rare) | (ylang == B.LANG.index('zu'))]))]:
    ix = np.flatnonzero(~np.isin(B.GROUP, sorted(groups)))
    a, b = B.score(lang, s7, ix)[0], B.score(lang, s7l, ix)[0]
    print(f'  {name}: {a:.4f} -> {b:.4f} ({b - a:+.4f})')

np.savez(B.ROOT / 'benchmark' / 'cond_prior_oof.npz', s7=s7, s7l=s7l, ctlB=ctlB, tauL=tauL, tauB=tauB)
