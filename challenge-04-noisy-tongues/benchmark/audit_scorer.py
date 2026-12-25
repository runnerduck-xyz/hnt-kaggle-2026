"""CLAUDE_S7C_SCORE_PLAN.md item 2: audit bench.py scoring of S5/S6/S7c against the archived assembly path.

Usage: python benchmark/audit_scorer.py > benchmark/audit_scorer.txt
Training OOF only; no test data.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file
from sklearn.metrics import f1_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

ROOT = B.ROOT
TAU = 0.2
ASM_CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
            'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
ASM_LANG = 'ar en es fr zu'.split()
print('== label order and masks')
print('  category order bench == assemble.py:', list(B.CATS) == ASM_CATS, '| language order bench == assemble.py:', list(B.LANG) == ASM_LANG)
print('  rows', len(B.F), 'unique ids', B.F.Id.nunique(), 'folds', np.bincount(B.FOLD).tolist(),
      'groups', len(np.unique(B.GROUP)), 'groups split across folds', int(sum(len(set(B.FOLD[B.GROUP == g])) > 1 for g in np.unique(B.GROUP))))
pri = load_file(str(ROOT / 'submission_02' / 'bundle_s7c' / 'weights' / 'priors.safetensors'))
pri2 = load_file(str(ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
print('  bundle_s7c priors == bundle_blend3_tau priors:', all(np.array_equal(pri[k], pri2[k]) for k in pri))
c = B.components()
subs = B.submissions(c)
yl, yc = B.Y_LANG, B.Y_CAT.argmax(1)

# union-of-labels metric vs sklearn with explicit union labels
def sk(y, p):
    lab = sorted(set(y) | set(p))
    return f1_score(y, p, labels=lab, average='macro', zero_division=0)
lt = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
ct = ((c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']).argmax(1)
s7 = B.score(lt, ct)
print(f'  union metric check: bench lang {s7[1]:.6f} vs sklearn {sk(yl, lt):.6f}; bench cat {s7[2]:.6f} vs sklearn {sk(yc, ct):.6f}')
print(f'  S7c reproduced: total {s7[0]:.4f} (recorded .7042) lang {s7[1]:.4f} cat {s7[2]:.4f}')

print('\n== seed averaging: bench (mean of per-seed log-softmax) vs assemble.py (log-softmax of mean raw logits)')
raw = {s: B._trackb('mil_{}_' + s + '.npz')[:, 5:] for s in ('42', '44', '45')}
rawa = {s: B._trackb('milabs_{}_' + s + '.npz')[:, 5:] for s in ('42', '44')}
tb_x3_check = np.mean([ls(raw[s], 1) for s in raw], 0)
print('  bench tb_x3 equals mean ls(mil 42/44/45):', bool(np.allclose(tb_x3_check, c['tb_x3'], atol=1e-5)))
tb_asm = ls(np.mean([raw[s] for s in raw], 0), 1)
ab_asm = ls(np.mean([rawa[s] for s in rawa], 0), 1)
ct_asm = ((c['dsp_aug12'] + tb_asm + ab_asm) / 3 - TAU * pri['log_prior_category']).argmax(1)
s7a = B.score(lt, ct_asm)
m, lo, hi, pr = B.paired((lt, ct), (lt, ct_asm))
print(f'  S7c assembly-style seed averaging: total {s7a[0]:.4f} cat {s7a[2]:.4f} vs bench {s7[0]:.4f}; changed {int((ct_asm != ct).sum())} clips; '
      f'paired {m:+.4f} [{lo:+.4f}, {hi:+.4f}]')
print('  note: deployed models are the five fold models averaged per seed, and DSP/language use full-data or fold-mean models;'
      ' OOF can only use the single held-out fold model, so this part of the gap is not measurable on training data.')

print('\n== S5, S6, S7c on identical rows (3113)')
rows = {'S5': subs['S5'], 'S6': subs['S6'], 'S6+lang tau': (lt, subs['S6'][1]), 'S6+cat tau': (subs['S6'][0], ct), 'S7c': (lt, ct)}
for k, (lp, cp) in rows.items():
    t = B.score(lp, cp)
    pf = [B.score(lp, cp, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
    print(f'  {k:12s} total {t[0]:.4f} lang {t[1]:.4f} cat {t[2]:.4f} | folds ' + ' '.join(f'{v:.4f}' for v in pf)
          + f' | mean of folds {np.mean(pf):.4f} (pooled - mean {t[0] - np.mean(pf):+.4f})')

print('\n== S7c vs S5: corrections and regressions (truth-correct flips), false positives, by label and proxy group')
for head, y, a, b, names in (('language', yl, subs['S5'][0], lt, B.LANG), ('category', yc, subs['S5'][1], ct, B.CATS)):
    fix = (a != y) & (b == y)
    brk = (a == y) & (b != y)
    print(f'  {head}: {int((a != b).sum())} changed, {int(fix.sum())} corrections in {len(set(B.GROUP[fix]))} groups, '
          f'{int(brk.sum())} regressions in {len(set(B.GROUP[brk]))} groups')
    for k, n in enumerate(names):
        fx, br = int((fix & (y == k)).sum()), int((brk & (y == k)).sum())
        fpa, fpb = int(((a == k) & (y != k)).sum()), int(((b == k) & (y != k)).sum())
        if fx or br or fpa != fpb:
            print(f'    {n:20s} corrections {fx:3d} ({len(set(B.GROUP[fix & (y == k)]))} groups) regressions {br:3d} '
                  f'({len(set(B.GROUP[brk & (y == k)]))} groups) | false positives S5 {fpa} -> S7c {fpb}')

print('\n== contribution of each label to the weighted delta S7c - S5 (0.4/|L| or 0.6/|C| x per-label F1 change)')
def per_label(y, p, k):
    tp = ((y == np.arange(k)[:, None]) & (p == np.arange(k)[:, None])).sum(1)
    t = np.bincount(y, minlength=k); q = np.bincount(p, minlength=k)
    used = (t + q) > 0
    return np.where(used, 2 * tp / np.maximum(t + q, 1), 0.0), used
tot = 0
for head, w, y, a, b, names, k in (('language', .4, yl, subs['S5'][0], lt, B.LANG, 5), ('category', .6, yc, subs['S5'][1], ct, B.CATS, 12)):
    fa, ua = per_label(y, a, k); fb, ub = per_label(y, b, k)
    print(f'  {head}: labels in union S5 {int(ua.sum())}, S7c {int(ub.sum())}')
    for j, n in enumerate(names):
        ca = w * fa[j] / ua.sum() if ua[j] else 0
        cb = w * fb[j] / ub.sum() if ub[j] else 0
        tot += cb - ca
        if abs(cb - ca) > 5e-4:
            print(f'    {n:20s} F1 {fa[j]:.3f} -> {fb[j]:.3f}  contribution {cb - ca:+.4f}')
print(f'  sum of contributions {tot:+.4f} (S7c - S5 total {B.score(lt, ct)[0] - B.score(*subs["S5"])[0]:+.4f})')

print('\n== drop each rare group (comedy, travel_events, autos_vehicles, howto_style, es, zu): S7c - S5')
rare_c = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
rare_g = sorted(set(B.GROUP[np.isin(yc, rare_c)]) | set(B.GROUP[np.isin(yl, [B.LANG.index('es'), B.LANG.index('zu')])]))
d = []
for g in rare_g:
    r = np.flatnonzero(B.GROUP != g)
    d.append(B.score(lt, ct, r)[0] - B.score(*subs['S5'], r)[0])
r = np.flatnonzero(~np.isin(B.GROUP, rare_g))
print(f'  {len(rare_g)} groups; drop-one deltas min {min(d):+.4f} median {np.median(d):+.4f} max {max(d):+.4f}; '
      f'all rare groups removed: {B.score(lt, ct, r)[0] - B.score(*subs["S5"], r)[0]:+.4f}')

print('\n== ranking vs decision, S7c blend category, per fold: AP (one-vs-rest on blend scores) and F1')
score = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']
P = np.exp(score - score.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
print('  class                   ' + ' '.join(f'   fold {f}   ' for f in range(5)) + '  (AP/F1; n held-out)')
for k, n in enumerate(B.CATS):
    cells = []
    for f in range(5):
        v = B.FOLD == f
        yk = yc[v] == k
        ap = average_precision_score(yk, P[v, k]) if yk.any() else np.nan
        f1 = f1_score(yk, ct[v] == k, zero_division=0)
        cells.append(f'{ap:.2f}/{f1:.2f} n{int(yk.sum()):3d}')
    print(f'  {n:22s} ' + ' '.join(cells))
