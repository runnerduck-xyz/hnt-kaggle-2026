"""S7 score audit: retrospective ablation of the already selected tau = 0.2 logit adjustment.

Uses saved grouped OOF logits (benchmark/bench.py components, verified folds b2ec71ce...) and the
official metric (0.4 language macro-F1 + 0.6 category macro-F1, union of true and predicted labels).
Priors are the bundle's weights/priors.safetensors (full training counts), as S7 ships them.

Usage: python benchmark/audit_s7.py > benchmark/audit_s7.txt
"""
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

TAU = 0.2
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
LP, CP = pri['log_prior_language'], pri['log_prior_category']

c = B.components()
lang_raw = c['lang_stack']
cat_s6 = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3          # mean log-softmax, as assemble.py
lang_s6, lang_tau = lang_raw.argmax(1), (lang_raw - TAU * LP).argmax(1)
catp_s6, catp_tau = cat_s6.argmax(1), (cat_s6 - TAU * CP).argmax(1)
subs = B.submissions(c)

cands = {
    'S5': subs['S5'],
    'S6': (lang_s6, catp_s6),
    'S6+lang_tau': (lang_tau, catp_s6),
    'S6+cat_tau': (lang_s6, catp_tau),
    'S7': (lang_tau, catp_tau),
}
assert np.array_equal(subs['S6'][1], catp_s6)


def per_class(true_idx, pred_idx, names):
    rows = []
    for k, n in enumerate(names):
        t, p = true_idx == k, pred_idx == k
        tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
        used = t.any() or p.any()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1) if used else float('nan')
        rows.append((n, int(t.sum()), int(p.sum()), tp, fp, fn, f1))
    return rows


ycat = B.Y_CAT.argmax(1)
print('== totals on pooled grouped OOF (3113 clips, 600 proxy groups)')
print(f'{"cand":12s} {"total":>7s} {"lang":>7s} {"cat":>7s}   per-fold totals')
for k, (lp, cp) in cands.items():
    t = B.score(lp, cp)
    pf = [B.score(lp, cp, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
    print(f'{k:12s} {t[0]:7.4f} {t[1]:7.4f} {t[2]:7.4f}   ' + ' '.join(f'{v:.4f}' for v in pf))

print('\n== paired group bootstrap vs S6 (1000 resamples of the 600 proxy groups): mean, 5%, 95%, P(gain>0)')
for k in ['S5', 'S6+lang_tau', 'S6+cat_tau', 'S7']:
    m, lo, hi, p = B.paired(cands['S6'], cands[k])
    print(f'{k:12s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P={p:.3f}')
m, lo, hi, p = B.paired(cands['S5'], cands['S7'])
print(f'{"S7 vs S5":12s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P={p:.3f}')

print('\n== language per class (truth n, predicted n, TP, FP, FN, F1)')
for name, lp in [('S6', lang_s6), ('S7/lang_tau', lang_tau)]:
    print(name)
    for r in per_class(B.Y_LANG, lp, B.LANG):
        print(f'  {r[0]:3s} n={r[1]:5d} pred={r[2]:5d} tp={r[3]:5d} fp={r[4]:4d} fn={r[5]:4d} f1={r[6]:.3f}')

print('\n== category per class (truth n, predicted n, TP, FP, FN, F1)')
for name, cp in [('S6', catp_s6), ('S7/cat_tau', catp_tau)]:
    print(name)
    for r in per_class(ycat, cp, B.CATS):
        print(f'  {r[0]:20s} n={r[1]:5d} pred={r[2]:5d} tp={r[3]:5d} fp={r[4]:4d} fn={r[5]:4d} f1={r[6]:.3f}')

print('\n== language sensitivity: drop each proxy group containing zu (or es) in turn; language-only tau effect')
for lab in ['zu', 'es']:
    k = B.LANG.index(lab)
    groups = sorted(set(B.GROUP[B.Y_LANG == k]))
    for g in groups:
        ix = np.flatnonzero(B.GROUP != g)
        a = B.score(lang_s6, catp_s6, ix)
        b = B.score(lang_tau, catp_s6, ix)
        nz = int(((B.GROUP == g) & (B.Y_LANG == k)).sum())
        hits = int(((B.GROUP == g) & (B.Y_LANG == k) & (lang_tau == k)).sum())
        print(f'  drop {lab} group {g} ({nz} {lab} clips, {hits} found by tau): '
              f'lang F1 {a[1]:.4f} -> {b[1]:.4f} ({b[1] - a[1]:+.4f}); weighted {b[0] - a[0]:+.4f}')
    allg = np.flatnonzero(~np.isin(B.GROUP, groups))
    a, b = B.score(lang_s6, catp_s6, allg), B.score(lang_tau, catp_s6, allg)
    print(f'  drop ALL {len(groups)} {lab} groups: lang F1 {a[1]:.4f} -> {b[1]:.4f} ({b[1] - a[1]:+.4f}); '
          f'weighted {b[0] - a[0]:+.4f}')

print('\n== category tau effect per fold (category F1 S6 -> cat_tau)')
for f in range(5):
    ix = np.flatnonzero(B.FOLD == f)
    print(f'  fold {f}: {B.score(lang_s6, catp_s6, ix)[2]:.4f} -> {B.score(lang_s6, catp_tau, ix)[2]:.4f}')

print('\n== category sensitivity: drop all proxy groups of one rare class; category-only tau effect')
for lab in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style', 'film_animation', 'sports']:
    k = B.CATS.index(lab)
    groups = sorted(set(B.GROUP[ycat == k]))
    ix = np.flatnonzero(~np.isin(B.GROUP, groups))
    a, b = B.score(lang_s6, catp_s6, ix), B.score(lang_s6, catp_tau, ix)
    print(f'  drop {len(groups):2d} {lab} groups ({int((ycat == k).sum())} clips): cat F1 {a[2]:.4f} -> {b[2]:.4f} '
          f'({b[2] - a[2]:+.4f}); weighted {b[0] - a[0]:+.4f}')
rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
groups = sorted(set(B.GROUP[np.isin(ycat, rare)]))
ix = np.flatnonzero(~np.isin(B.GROUP, groups))
a, b = B.score(lang_s6, catp_s6, ix), B.score(lang_s6, catp_tau, ix)
print(f'  drop all {len(groups)} groups of the four rarest classes: cat F1 {a[2]:.4f} -> {b[2]:.4f} ({b[2] - a[2]:+.4f})')
m, lo, hi, p = B.paired(cands['S6'], cands['S6+cat_tau'])
print(f'  (reference) cat_tau paired vs S6 on all groups: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P={p:.3f}')
