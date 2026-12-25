import sys
from pathlib import Path
import numpy as np
from scipy.special import log_softmax as ls, softmax
from safetensors.numpy import load_file
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
sys.path.insert(0, r'C:\Users\iiiss\Desktop\HNT\Challenge 4\benchmark')
import bench as B
TAU = 0.2
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_blend3_tau' / 'weights' / 'priors.safetensors'))
c = B.components()
S = (c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']
y = B.Y_CAT.argmax(1); pred = S.argmax(1); P = softmax(S, 1)
print('S7c category macro-F1', round(f1_score(y, pred, average='macro'), 4), 'acc', round((pred == y).mean(), 4))
rank = (S > S[np.arange(len(y)), y][:, None]).sum(1)  # 0 = top
print(f"{'class':20s} {'n':>5s} {'F1':>5s} {'AUROC':>6s} {'AP':>5s} {'bestF1':>6s} {'top1':>5s} {'top2':>5s} {'top3':>5s} {'medrank':>7s}")
for k, name in enumerate(B.CATS):
    t = (y == k)
    if t.sum() == 0: continue
    s = S[:, k] - np.delete(S, k, 1).max(1)  # margin vs best other class
    auc = roc_auc_score(t, s); ap = average_precision_score(t, s)
    # best F1 over thresholds on this one-vs-rest margin
    o = np.argsort(-s); tp = np.cumsum(t[o]); fp = np.cumsum(~t[o])
    f = 2 * tp / (tp + fp + t.sum()); best = f.max()
    f1 = f1_score(y == k, pred == k)
    r = rank[t]
    print(f"{name:20s} {t.sum():5d} {f1:5.3f} {auc:6.3f} {ap:5.3f} {best:6.3f} {np.mean(r==0):5.2f} {np.mean(r<=1):5.2f} {np.mean(r<=2):5.2f} {np.median(r):7.1f}")
# confident errors: among misclassified clips of each weak class, share where the true-class prob < 0.05
print()
for name in ['entertainment', 'news_politics', 'nonprofits_activism', 'howto_style', 'sports', 'people_blogs']:
    k = B.CATS.index(name); t = (y == k) & (pred != k)
    print(f"{name:20s} misclassified {t.sum():4d}; true-class prob median {np.median(P[t, k]):.3f}; <0.05: {np.mean(P[t, k] < 0.05):.2f}; winner prob median {np.median(P[t].max(1)):.3f}")
# per-component macro F1 alone
for key in ['dsp_aug12', 'tb_x3', 'tb_abs2']:
    print(key, 'alone macro-F1', round(f1_score(y, (c[key] - TAU * pri['log_prior_category']).argmax(1), average='macro'), 4),
          'raw', round(f1_score(y, c[key].argmax(1), average='macro'), 4))
# agreement between components (are they "similar predictions"?)
a = {k: c[k].argmax(1) for k in ['dsp_aug12', 'tb_x3', 'tb_abs2']}
print('agree dsp/tb', round((a['dsp_aug12'] == a['tb_x3']).mean(), 3), 'tb/tbabs', round((a['tb_x3'] == a['tb_abs2']).mean(), 3), 'dsp/tbabs', round((a['dsp_aug12'] == a['tb_abs2']).mean(), 3))
both_wrong = (a['dsp_aug12'] != y) & (a['tb_x3'] != y) & (a['tb_abs2'] != y)
any_right = (a['dsp_aug12'] == y) | (a['tb_x3'] == y) | (a['tb_abs2'] == y)
print('all three wrong', round(both_wrong.mean(), 3), '; blend wrong but some member right', round(((pred != y) & any_right).mean(), 3), '; blend wrong', round((pred != y).mean(), 3))
print()
g = None
for name in ('GROUPS', 'GROUP', 'groups', 'G'):
    if hasattr(B, name): g = np.asarray(getattr(B, name)); break
if g is None:
    import pandas as pd
    f = pd.read_csv(B.ROOT / 'grouped_01' / 'folds.csv'); print('folds cols', list(f.columns)); g = f.iloc[:, [i for i, cname in enumerate(f.columns) if 'group' in cname.lower()][0]].values
wrong = pred != y
import collections
gw = collections.defaultdict(list)
for gi, w in zip(g, wrong): gw[gi].append(w)
rate = {k: np.mean(v) for k, v in gw.items()}
r = np.array([rate[gi] for gi in g])
print('errors in groups where >=50% of clips wrong:', round(wrong[r >= .5].sum() / wrong.sum(), 3), '; groups with >=50% wrong:', sum(1 for v in rate.values() if v >= .5), 'of', len(rate))
# within-group consistency of predicted label among wrong clips
same = []
for k in gw:
    idx = np.where((g == k) & wrong)[0]
    if len(idx) >= 2: same.append(np.mean(pred[idx] == collections.Counter(pred[idx]).most_common(1)[0][0]))
print('wrong clips sharing their group\'s most common wrong label (groups with >=2 wrong):', round(np.mean(same), 3))
