"""CLAUDE_S7C_SCORE_PLAN.md item 1: E0/E1 (trackb_con.py) in the exact score_src.py fixed blend.

The candidate's log-softmax replaces mil_42 inside S7c's Track B mean; S7c language, dsp_aug12, milabs and the
0.2 x log prior correction untouched. Primary endpoint: pooled weighted official score on folds 1-3.
Also folds 0/4 (discovery), all five, standalone category F1 (diagnostic), the plan-item-4 gate for all five,
and a sensitivity rerun with training-fold priors (log of training-fold category frequencies) for every arm.
Usage: python benchmark/score_con_full.py > benchmark/score_con_full.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

TAU = 0.2
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
yc = B.Y_CAT.argmax(1)
mil42 = ls(B._trackb('mil_{}_42.npz')[:, 5:], 1)
arms = {'E0': ls(B._trackb('conE0_{}_42.npz')[:, 5:], 1), 'E1': ls(B._trackb('conE1_{}_42.npz')[:, 5:], 1)}

# training-fold priors (sensitivity): row-wise prior for the fold each clip is held out from
fold_prior = np.zeros((len(yc), 12))
for f in range(5):
    cnt = np.bincount(yc[B.FOLD != f], minlength=12).astype(float)
    fold_prior[B.FOLD == f] = np.log(np.maximum(cnt, 1) / cnt.sum())


def blend(cand, prior):
    tb = c['tb_x3'] + (cand - mil42) / 3
    return ((c['dsp_aug12'] + tb + c['tb_abs2']) / 3 - TAU * prior).argmax(1)


def ix(folds):
    return np.flatnonzero(np.isin(B.FOLD, folds))


for pname, prior in (('global prior (deployed)', pri['log_prior_category']), ('training-fold priors (sensitivity)', fold_prior)):
    P = {'S7c': blend(mil42, prior), 'E0': blend(arms['E0'], prior), 'E1': blend(arms['E1'], prior)}
    if pname.startswith('global'):
        ref = ((c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']).argmax(1)
        assert np.array_equal(P['S7c'], ref), 'S7c reconstruction failed'
    print(f'\n######## {pname}')
    for name, folds in (('folds 1-3 (primary)', [1, 2, 3]), ('folds 0,4 (discovery)', [0, 4]), ('all five', [0, 1, 2, 3, 4])):
        r = ix(folds)
        print(f'== {name}')
        for k, p in P.items():
            t = B.score(lang, p, r)
            pf = [B.score(lang, p, ix([f]))[0] for f in folds]
            print(f'  {k:4s} pooled total {t[0]:.4f} cat {t[2]:.4f} | ' + ' '.join(f'f{f} {v:.4f}' for f, v in zip(folds, pf)))
        for a, b in (('E1', 'E0'), ('E1', 'S7c'), ('E0', 'S7c')):
            d = B.score(lang, P[a], r)[0] - B.score(lang, P[b], r)[0]
            fg = [B.score(lang, P[a], ix([f]))[0] - B.score(lang, P[b], ix([f]))[0] for f in folds]
            print(f'  {a}-{b}: pooled {d:+.4f}; per fold ' + ' '.join(f'{g:+.4f}' for g in fg) + f'; folds up {sum(g > 0 for g in fg)}/{len(folds)}')
    if pname.startswith('global'):
        r = ix([1, 2, 3])
        d10 = B.score(lang, P['E1'], r)[0] - B.score(lang, P['E0'], r)[0]
        d1s = B.score(lang, P['E1'], r)[0] - B.score(lang, P['S7c'], r)[0]
        up = sum(B.score(lang, P['E1'], ix([f]))[0] > B.score(lang, P['S7c'], ix([f]))[0] for f in (1, 2, 3))
        print(f'\nITEM-1 RULE (folds 1-3: E1 > E0 pooled, E1 > S7c pooled, E1 > S7c on >= 2 of 3 folds): '
              f'{"CONTINUE" if d10 > 0 and d1s > 0 and up >= 2 else "STOP E1"} ({d10:+.4f}, {d1s:+.4f}, {up}/3)')
        print('\n== plan item 4 gate, all five folds, global prior')
        rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
        rg = sorted(set(B.GROUP[np.isin(yc, rare)]))
        keep = np.flatnonzero(~np.isin(B.GROUP, rg))
        lab = sorted(set(yc[keep]))
        for k in ('E1', 'E0'):
            d = B.score(lang, P[k])[0] - B.score(lang, P['S7c'])[0]
            m, lo, hi, pr = B.paired((lang, P['S7c']), (lang, P[k]))
            fg = [B.score(lang, P[k], ix([f]))[0] - B.score(lang, P['S7c'], ix([f]))[0] for f in range(5)]
            dr = B.score(lang, P[k], keep)[0] - B.score(lang, P['S7c'], keep)[0]
            fl = f1_score(yc[keep], P[k][keep], labels=lab, average='macro', zero_division=0) - \
                f1_score(yc[keep], P['S7c'][keep], labels=lab, average='macro', zero_division=0)
            ok = d >= .010 and pr >= .85 and sum(g > 0 for g in fg) >= 4 and dr > 0
            print(f'  {k} - S7c: pooled {d:+.4f}; bootstrap {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P {pr:.3f}; folds ' + ' '.join(f'{g:+.4f}' for g in fg)
                  + f' ({sum(g > 0 for g in fg)}/5 up, worst {min(fg):+.4f}); without {len(rg)} rare groups {dr:+.4f}; '
                  f'fixed-label cat F1 without rare groups {fl:+.4f}; changes {int((P[k] != P["S7c"]).sum())} -> {"PASS" if ok else "FAIL"}')
            ch = np.flatnonzero(P[k] != P['S7c'])
            fix = ch[P[k][ch] == yc[ch]]; brk = ch[P['S7c'][ch] == yc[ch]]
            print(f'    corrections {len(fix)} in {len(set(B.GROUP[fix]))} groups ({", ".join(f"{B.CATS[j]} {int((yc[fix] == j).sum())}" for j in sorted(set(yc[fix])))}); '
                  f'regressions {len(brk)} in {len(set(B.GROUP[brk]))} groups ({", ".join(f"{B.CATS[j]} {int((yc[brk] == j).sum())}" for j in sorted(set(yc[brk])))})')

print('\n== standalone category macro-F1 (raw argmax, diagnostic)')
for k, z in (('mil_42', mil42), ('E0', arms['E0']), ('E1', arms['E1'])):
    print(f'  {k:6s} ' + ' '.join(f'f{f} {f1_score(yc[B.FOLD == f], z[B.FOLD == f].argmax(1), average="macro"):.4f}' for f in range(5))
          + f' | pooled {f1_score(yc, z.argmax(1), average="macro"):.4f}')
