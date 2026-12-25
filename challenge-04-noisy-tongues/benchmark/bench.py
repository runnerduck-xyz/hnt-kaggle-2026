"""Local benchmark that mirrors the Kaggle metric for Noisy Tongues.

Metric (official Evaluation page): 0.4 * language macro-F1 + 0.6 * categories macro-F1.
Both macro-F1s average per-label F1 over the UNION of labels present in truth or
predictions. Categories are multi-label (pipe-separated); each label is scored
independently. Train truth is single-label.

Evaluation data: pooled grouped out-of-fold predictions on the 3,113 non-silent
training clips (grouped_01/folds.csv, proxy video groups). Public/private draws
sample whole proxy groups (~34% public) to mimic the hidden split.

Usage:
    python benchmark/bench.py                # score registered candidates + calibration
    from bench import score, draws, paired  # in other scripts
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_softmax as ls

ROOT = Path(__file__).resolve().parent.parent
F = pd.read_csv(ROOT / 'grouped_01' / 'folds.csv')
LANG = sorted(F.language.unique())
CATS = sorted(F.categories.unique())
Y_LANG = F.language.map(LANG.index).values
Y_CAT = np.zeros((len(F), len(CATS)), bool)
Y_CAT[np.arange(len(F)), F.categories.map(CATS.index).values] = True
GROUP = F.group.values
FOLD = F.fold.values


def macro_f1_multilabel(truth, pred):
    """truth, pred: (n, k) bool. Per-label F1 over labels in truth OR pred, then mean."""
    tp = (truth & pred).sum(0)
    t = truth.sum(0)
    p = pred.sum(0)
    used = (t + p) > 0
    f1 = np.where(used, 2 * tp / np.maximum(t + p, 1), 0.0)
    return f1[used].mean()


def onehot(idx, k):
    z = np.zeros((len(idx), k), bool)
    z[np.arange(len(idx)), idx] = True
    return z


def score(lang_pred, cat_pred, ix=None):
    """lang_pred: (n,) int; cat_pred: (n,12) bool (or (n,) int for single-label). Returns (total, lang, cat)."""
    if cat_pred.ndim == 1:
        cat_pred = onehot(cat_pred, len(CATS))
    ix = np.arange(len(F)) if ix is None else ix
    lf = macro_f1_multilabel(onehot(Y_LANG[ix], len(LANG)), onehot(lang_pred[ix], len(LANG)))
    cf = macro_f1_multilabel(Y_CAT[ix], cat_pred[ix])
    return .4 * lf + .6 * cf, lf, cf


_UG = np.unique(GROUP)
_IDX = {u: np.flatnonzero(GROUP == u) for u in _UG}


def draws(cands, n=500, frac=.34, seed=0):
    """Public-like draws: sample `frac` of proxy groups without replacement. Returns {name: array of totals}."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in cands}
    for _ in range(n):
        g = rng.choice(_UG, int(round(frac * len(_UG))), replace=False)
        ix = np.concatenate([_IDX[u] for u in g])
        for k, (lp, cp) in cands.items():
            out[k].append(score(lp, cp, ix)[0])
    return {k: np.array(v) for k, v in out.items()}


def paired(a, b, n=1000, seed=0):
    """Group bootstrap of total(b) - total(a). a, b: (lang_pred, cat_pred). Returns mean, 5%, 95%, P(gain>0)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        ix = np.concatenate([_IDX[u] for u in rng.choice(_UG, len(_UG))])
        d.append(score(*b, ix)[0] - score(*a, ix)[0])
    d = np.array(d)
    return d.mean(), np.percentile(d, 5), np.percentile(d, 95), (d > 0).mean()


# ---- registered OOF components (all rows in folds.csv order) ----
def _trackb(pattern):
    z = np.zeros((len(F), 17), 'f')
    for k in range(5):
        va = FOLD == k
        d = np.load(ROOT / 'trackb' / pattern.format(k))
        assert list(d['ids']) == list(F.Id[va])
        z[va] = d['logits']
    return z


def components():
    c = {}
    c['lang_stack'] = np.load(ROOT / 'grouped_03' / 'extended' / 'stack.npz')['logits'][:, :5]
    c['dsp_orig'] = ls(np.load(ROOT / 'aug_dsp' / 'oof_orig.npz')['logits'][:, 5:], 1)
    c['dsp_aug4'] = ls(np.load(ROOT / 'aug_dsp' / 'oof_aug.npz')['logits'][:, 5:], 1)
    c['dsp_aug12'] = ls(np.load(ROOT / 'aug_dsp' / 'oof_tta_13.npz')['noTTA'][:, 5:], 1)
    c['tb_s42'] = ls(np.load(ROOT / 'trackb' / 'oof.npy')[:, 5:], 1)
    c['tb_x3'] = np.mean([c['tb_s42']] + [ls(_trackb('mil_{}_' + s + '.npz')[:, 5:], 1) for s in ('44', '45')], 0)
    c['tb_abs2'] = np.mean([ls(_trackb('milabs_{}_' + s + '.npz')[:, 5:], 1) for s in ('42', '44')], 0)
    return c


def submissions(c):
    """OOF equivalents of public submissions S2-S6 (S1 used a different, ungrouped recipe)."""
    lp = c['lang_stack'].argmax(1)
    return {
        'S2': (lp, c['dsp_orig'].argmax(1)),
        'S3': (lp, c['dsp_aug4'].argmax(1)),
        'S4': (lp, (c['dsp_aug4'] + c['tb_s42']).argmax(1)),
        'S5': (lp, (c['dsp_aug12'] + c['tb_x3']).argmax(1)),
        'S6': (lp, (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']).argmax(1)),
    }


PUBLIC = {'S2': .50460, 'S3': .53999, 'S4': .58134, 'S5': .58999}

if __name__ == '__main__':
    c = components()
    subs = submissions(c)
    print('pooled OOF (total, language, category):')
    for k, v in subs.items():
        t, l, cf = score(*v)
        print(f'  {k}: {t:.4f}  lang {l:.4f}  cat {cf:.4f}  public {PUBLIC.get(k, "-")}')
    d = draws(subs, n=400)
    print('public-like draws (34% of groups): mean [5%, 95%]')
    for k, v in d.items():
        print(f'  {k}: {v.mean():.4f} [{np.percentile(v, 5):.4f}, {np.percentile(v, 95):.4f}]')
    ks = [k for k in PUBLIC]
    oof = np.array([score(*subs[k])[0] for k in ks])
    pub = np.array([PUBLIC[k] for k in ks])
    print('calibration S2-S5: public - OOF =', np.round(pub - oof, 4), 'mean offset', round((pub - oof).mean(), 4),
          'rank agreement', list(np.argsort(oof)) == list(np.argsort(pub)))
    for a, b in [('S4', 'S5'), ('S5', 'S6')]:
        m, lo, hi, p = paired(subs[a], subs[b], n=600)
        print(f'paired {b} - {a}: mean {m:+.4f} 90% CI [{lo:+.4f}, {hi:+.4f}] P(gain>0) {p:.2f}')
