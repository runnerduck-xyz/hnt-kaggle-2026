"""Rare-label decoding with nested cutoffs (pre-registered in comparisons.md 09:47)."""
import sys, itertools
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmark'))
import bench as B  # noqa: E402

pri = load_file(str(ROOT / 'submission_02' / 'bundle_s7c' / 'weights' / 'priors.safetensors'))
c = B.components()
L = c['lang_stack'] - .2 * pri['log_prior_language']
S = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - .2 * pri['log_prior_category']
yl, yc = B.Y_LANG, B.Y_CAT.argmax(1)
RARE = [B.CATS.index(n) for n in ['autos_vehicles', 'comedy', 'film_animation', 'howto_style', 'sports', 'travel_events', 'nonprofits_activism']]
ES, ZU = B.LANG.index('es'), B.LANG.index('zu')
DG = [None, .25, .5, .75, 1, 1.5, 2, 3]
BG = [0, .25, .5, 1, 1.5, 2, 3]
top = S.argmax(1)
base_cat = B.onehot(top, 12)
base_lang = L.argmax(1)


def cat_pred(d):
    p = base_cat.copy()
    if d is None:
        return p
    gap = S[np.arange(len(S)), top][:, None] - S
    m = np.zeros_like(p); m[:, RARE] = True
    return p | (m & (gap <= d))


def lang_pred(be, bz):
    z = L.copy(); z[:, ES] += be; z[:, ZU] += bz
    return z.argmax(1)


CP = {d: cat_pred(d) for d in DG}
LP = {(a, b): lang_pred(a, b) for a in BG for b in BG}
F = B.FOLD
out = {}
for arm in ('A', 'B', 'AB'):
    nl, nc = base_lang.copy(), base_cat.copy()
    picks = []
    for f in range(5):
        tr = np.flatnonzero(F != f); va = F == f
        dset = DG if 'A' in arm else [None]
        bset = list(LP) if 'B' in arm else [(0, 0)]
        best = max(((B.score(LP[b], CP[d], tr)[0], d, b) for d in dset for b in bset), key=lambda x: x[0])
        picks.append(best[1:])
        nl[va] = LP[best[2]][va]; nc[va] = CP[best[1]][va]
    dset = DG if 'A' in arm else [None]; bset = list(LP) if 'B' in arm else [(0, 0)]
    full = max(((B.score(LP[b], CP[d])[0], d, b) for d in dset for b in bset), key=lambda x: x[0])
    out[arm] = (nl, nc, picks, full)

rare_c = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
rg = sorted(set(B.GROUP[np.isin(yc, rare_c)])); keep = np.flatnonzero(~np.isin(B.GROUP, rg))
a = B.score(base_lang, base_cat)
print(f'S7c total {a[0]:.4f} lang {a[1]:.4f} cat {a[2]:.4f}')
for arm, (nl, nc, picks, full) in out.items():
    b = B.score(nl, nc)
    fg = [B.score(nl, nc, np.flatnonzero(F == f))[0] - B.score(base_lang, base_cat, np.flatnonzero(F == f))[0] for f in range(5)]
    m, lo, hi, pr = B.paired((base_lang, base_cat), (nl, nc))
    dr = B.score(nl, nc, keep)[0] - B.score(base_lang, base_cat, keep)[0]
    ok = b[0] - a[0] >= .010 and sum(g > 0 for g in fg) >= 4 and pr >= .85 and dr > 0
    print(f'\nARM {arm} nested: total {b[0]:.4f} lang {b[1]:.4f} cat {b[2]:.4f}; pooled {b[0]-a[0]:+.4f}; folds ' + ' '.join(f'{g:+.4f}' for g in fg)
          + f' ({sum(g > 0 for g in fg)}/5); bootstrap {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P {pr:.3f}; without rare groups {dr:+.4f} -> {"PASS" if ok else "FAIL"}')
    print('  per-fold picks (delta, (b_es, b_zu)):', picks)
    print(f'  all-five argmax: total {full[0]:.4f} delta {full[1]} bias {full[2]}')
    extra = nc & ~base_cat
    print('  appended labels:', {B.CATS[k]: (int(extra[:, k].sum()), int((extra[:, k] & (yc == k)).sum())) for k in RARE if extra[:, k].any()}, '(added, TP)')
    print('  lang pred counts', np.bincount(nl, minlength=5).tolist(), 'es/zu F1 nested', [round(2 * int(((nl == k) & (yl == k)).sum()) / max(int((nl == k).sum() + (yl == k).sum()), 1), 3) for k in (ES, ZU)])
print('\nfull-data landscape, arm A (delta: total, cat):', {str(d): tuple(round(x, 4) for x in B.score(base_lang, CP[d])[::2]) for d in DG})
print('full-data landscape, arm B es-only (b_es: total, lang):', {b: tuple(round(x, 4) for x in B.score(LP[(b, 0)], base_cat)[:2]) for b in BG})
print('full-data landscape, arm B zu-only (b_zu: total, lang):', {b: tuple(round(x, 4) for x in B.score(LP[(0, b)], base_cat)[:2]) for b in BG})
