"""Train-only check: does a class-balanced test change the ranking of S2-S7? (peer review point 1)

Each clip is weighted so every class counts equally and every proxy source group counts equally
within its class: w = 1 / (n_groups_in_class * n_clips_in_group). Weighted union-of-labels macro-F1.
Scenarios: natural; per-head balanced (category head by category, language head by language);
both heads weighted by category balance; both heads weighted by language balance.
Usage: python benchmark/balanced_check.py > benchmark/balanced_check.txt
"""
import sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

TAU = 0.2
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
subs = B.submissions(c)
lt = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
s6c = c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']
ct = (s6c / 3 - TAU * pri['log_prior_category']).argmax(1)
subs['S6+lang tau'] = (lt, subs['S6'][1])
subs['S6+cat tau'] = (subs['S6'][0], ct)
subs['S7c'] = (lt, ct)
PUB = dict(B.PUBLIC, S7c=.59054)
yl, yc = B.Y_LANG, B.Y_CAT.argmax(1)


def weights(y):
    w = np.zeros(len(y))
    for k in np.unique(y):
        m = y == k
        gs = np.unique(B.GROUP[m])
        for g in gs:
            mm = m & (B.GROUP == g)
            w[mm] = 1 / (len(gs) * mm.sum())
    return w / w.sum() * len(y)


def wf1(truth, pred, k, w):
    t = np.bincount(truth, w, k); p = np.bincount(pred, w, k); tp = np.bincount(truth[truth == pred], w[truth == pred], k)
    used = (np.bincount(truth, minlength=k) + np.bincount(pred, minlength=k)) > 0
    return (2 * tp[used] / np.maximum(t[used] + p[used], 1e-12)).mean()


wc, wl, one = weights(yc), weights(yl), np.ones(len(yc))
SC = {'natural': (one, one), 'per-head balanced': (wl, wc), 'both by category balance': (wc, wc),
      'both by language balance': (wl, wl)}
res = {}
for sn, (wlang, wcat) in SC.items():
    print(f'\n== {sn}  (total, language, category; public where known)')
    for k, (lp, cp) in subs.items():
        L, C = wf1(yl, lp, 5, wlang), wf1(yc, cp, 12, wcat)
        res[(sn, k)] = .4 * L + .6 * C
        print(f'  {k:12s} {.4 * L + .6 * C:.4f}  lang {L:.4f}  cat {C:.4f}  public {PUB.get(k, "-")}')
print('\n== agreement with public over S2, S3, S4, S5, S7c')
ks = ['S2', 'S3', 'S4', 'S5', 'S7c']
pub = np.array([PUB[k] for k in ks])
for sn in SC:
    v = np.array([res[(sn, k)] for k in ks])
    rk = lambda a: np.argsort(np.argsort(a))
    rho = np.corrcoef(rk(v), rk(pub))[0, 1]
    print(f'  {sn:26s} Spearman {rho:+.2f}  Pearson {np.corrcoef(v, pub)[0, 1]:+.3f}  '
          f'S7c - S5 {res[(sn, "S7c")] - res[(sn, "S5")]:+.4f} (public +0.0006)  mean OOF-public gap {np.mean(v - pub):+.4f}')
