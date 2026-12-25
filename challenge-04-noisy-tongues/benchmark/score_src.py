"""Scorer for the source-invariance screen (srcA/B/C), as pre-registered in comparisons.md.

Usage: python benchmark/score_src.py [folds...]   (default 0 4)
Primary metric: held-out category macro-F1 from raw argmax (no prior, no tau).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
TB = ROOT / 'trackb'
F = pd.read_csv(ROOT / 'grouped_01' / 'folds.csv').set_index('Id')
CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
        'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
PRI = ['news_politics', 'nonprofits_activism', 'sports', 'howto_style', 'entertainment']
TINY = ['travel_events', 'comedy']
folds = [int(a) for a in sys.argv[1:]] or [0, 4]
ARMS = ['mil', 'A', 'B', 'C', 'E0', 'E1']


def load(arm, f):
    p = TB / (f'mil_{f}_42.npz' if arm == 'mil' else (f'con{arm}_{f}_42.npz' if arm.startswith('E') else f'src{arm}_{f}_42.npz'))
    if not p.exists():
        return None
    d = np.load(p)
    return d


def ap_per_class(yc, P):
    out = {}
    for k, name in enumerate(CATS):
        t = yc == k
        out[name] = average_precision_score(t, P[:, k]) if t.any() else np.nan
    return out


res, pooled = {}, {a: ([], [], []) for a in ARMS}
for f in folds:
    ref = None
    for arm in ARMS:
        d = load(arm, f)
        if d is None:
            continue
        ids = d['ids']
        if ref is None:
            ref = ids
        assert np.array_equal(ids, ref), 'held-out ids differ between arms'
        yc = F.loc[ids, 'categories'].map(CATS.index).values
        S = d['logits'][:, 5:]
        pred = S.argmax(1)
        res[(arm, f)] = dict(f1=f1_score(yc, pred, average='macro'), ap=ap_per_class(yc, softmax(S, 1)),
                             cls_f1=dict(zip(CATS, f1_score(yc, pred, labels=range(12), average=None, zero_division=0))))
        pooled[arm][0].append(yc); pooled[arm][1].append(pred); pooled[arm][2].append(F.loc[ids, 'group'].values)

print('== category macro-F1 (raw argmax), per fold and pooled over', folds)
print(f"{'arm':5s}" + ''.join(f'  fold{f}' for f in folds) + '  pooled')
for arm in ARMS:
    if not all((arm, f) in res for f in folds):
        continue
    yc, pr = np.concatenate(pooled[arm][0]), np.concatenate(pooled[arm][1])
    print(f'{arm:5s}' + ''.join(f"  {res[(arm, f)]['f1']:.4f}" for f in folds) + f'  {f1_score(yc, pr, average="macro"):.4f}')

print('\n== paired deltas (category macro-F1)')
rng = np.random.default_rng(0)
for a, b in [('A', 'mil'), ('B', 'A'), ('C', 'B'), ('C', 'A'), ('E1', 'E0'), ('E1', 'A'), ('E0', 'A'), ('E0', 'mil'), ('E1', 'mil')]:
    if not all((x, f) in res for x in (a, b) for f in folds):
        continue
    per = [res[(a, f)]['f1'] - res[(b, f)]['f1'] for f in folds]
    yc = np.concatenate(pooled[a][0]); pa = np.concatenate(pooled[a][1]); pb = np.concatenate(pooled[b][1])
    g = np.concatenate(pooled[a][2]); ug = np.unique(g); gi = [np.flatnonzero(g == u) for u in ug]
    bs = []
    for _ in range(1000):
        ix = np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))])
        bs.append(f1_score(yc[ix], pa[ix], average='macro') - f1_score(yc[ix], pb[ix], average='macro'))
    bs = np.array(bs)
    print(f'{a} - {b}: per fold ' + ' '.join(f'{x:+.4f}' for x in per) +
          f'; pooled {f1_score(yc, pa, average="macro") - f1_score(yc, pb, average="macro"):+.4f}'
          f'; group bootstrap mean {bs.mean():+.4f} [{np.quantile(bs, .05):+.4f}, {np.quantile(bs, .95):+.4f}] P(gain) {np.mean(bs > 0):.2f}')

print('\n== per-class AP and F1 (priority topics, then tiny-support classes), per fold')
for name in PRI + TINY:
    line = f'{name:20s}'
    for f in folds:
        line += f' | f{f} ' + ' '.join(f"{arm}:{res[(arm, f)]['ap'][name]:.3f}/{res[(arm, f)]['cls_f1'][name]:.2f}"
                                       for arm in ARMS if (arm, f) in res)
    print(line + ('   (tiny support)' if name in TINY else ''))
for a, b in [('B', 'A'), ('C', 'B'), ('C', 'A'), ('E1', 'E0'), ('E1', 'A')]:
    for f in folds:
        if (a, f) in res and (b, f) in res:
            d = [res[(a, f)]['ap'][n] - res[(b, f)]['ap'][n] for n in PRI]
            print(f'mean AP change over priority topics {a}-{b} fold {f}: {np.nanmean(d):+.4f}  ({", ".join(f"{n[:6]} {x:+.3f}" for n, x in zip(PRI, d))})')

print('\n== official category macro-F1 (bench.macro_f1_multilabel, union of true and predicted labels)')
print('decoders fixed before the pilot: D0 = one label by argmax; D1 = S7c rule, argmax(log_softmax - 0.2 * log training-fold prior)')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as BN  # noqa: E402
from scipy.special import log_softmax as lsm  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402
assert BN.CATS == CATS
comp = BN.components()
pri = load_file(str(ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
lang_s7c = (comp['lang_stack'] - 0.2 * pri['log_prior_language']).argmax(1)
off = {}
for f in folds:
    va = np.flatnonzero(BN.FOLD == f)
    trc = BN.Y_CAT[BN.FOLD != f].sum(0) + 1e-3
    lp = np.log(trc / trc.sum())
    s7c = ((comp['dsp_aug12'] + comp['tb_x3'] + comp['tb_abs2']) / 3 - 0.2 * pri['log_prior_category']).argmax(1)
    base_mil = lsm(load('mil', f)['logits'][:, 5:], 1)
    for arm in ARMS:
        d = load(arm, f)
        if d is None:
            continue
        assert np.array_equal(d['ids'], BN.F.Id.values[va])
        Lg = lsm(d['logits'][:, 5:], 1)
        d0 = BN.macro_f1_multilabel(BN.Y_CAT[va], BN.onehot(Lg.argmax(1), 12))
        d1 = BN.macro_f1_multilabel(BN.Y_CAT[va], BN.onehot((Lg - 0.2 * lp).argmax(1), 12))
        # fixed blend: candidate replaces mil_42 inside S7c's Track B mean; language and decoder untouched
        tb = comp['tb_x3'][va] + (Lg - base_mil) / 3
        bl = ((comp['dsp_aug12'][va] + tb + comp['tb_abs2'][va]) / 3 - 0.2 * pri['log_prior_category']).argmax(1)
        tot, lf, cf = BN.score(lang_s7c[va], bl, None) if False else (None, None, None)
        cf = BN.macro_f1_multilabel(BN.Y_CAT[va], BN.onehot(bl, 12))
        lf = BN.macro_f1_multilabel(BN.onehot(BN.Y_LANG[va], 5), BN.onehot(lang_s7c[va], 5))
        off[(arm, f)] = (d0, d1, cf, .4 * lf + .6 * cf)
    s7 = BN.macro_f1_multilabel(BN.Y_CAT[va], BN.onehot(s7c[va], 12))
    print(f'fold {f}: S7c blend category {s7:.4f} (its tau was tuned on all OOF, in-sample reference only)')
print(f"{'arm':5s} {'fold':>4s} {'D0 argmax':>10s} {'D1 S7c-rule':>12s} {'blend cat':>10s} {'blend total':>12s}")
for f in folds:
    for arm in ARMS:
        if (arm, f) in off:
            print(f'{arm:5s} {f:4d} ' + ' '.join(f'{x:>10.4f}' for x in off[(arm, f)]))

print('\n== group-identity probe (logistic regression on frozen clip embeddings, 800-clip training sample)')
for f in folds:
    for arm in ['A', 'B', 'C']:
        d = load(arm, f)
        if d is None or 'u_tr' not in d.files:
            continue
        g = F.loc[d['ids_tr'], 'group'].values
        keep = np.isin(g, [u for u, k in zip(*np.unique(g, return_counts=True)) if k >= 4])
        X, yg = d['u_tr'][keep], g[keep]
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        acc = []
        for tri, tei in StratifiedKFold(2, shuffle=True, random_state=0).split(X, yg):
            m = LogisticRegression(max_iter=2000, C=0.1).fit(X[tri], yg[tri])
            acc.append((m.predict(X[tei]) == yg[tei]).mean())
        maj = np.bincount(np.unique(yg, return_inverse=True)[1]).max() / len(yg)
        print(f'fold {f} {arm}: {keep.sum()} clips in {len(np.unique(yg))} groups; probe acc {np.mean(acc):.3f} (majority {maj:.3f})')
    import json
    p = TB / f'srcC_{f}_42.json'
    if p.exists():
        h = json.loads(p.read_text())['group_head_history']
        print(f'fold {f} C head training-batch group acc by step: ' + ', '.join(f"{x['step']}:{x['group_acc']:.2f}(lam {x['lam']})" for x in h))
