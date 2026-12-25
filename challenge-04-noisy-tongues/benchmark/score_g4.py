"""Score the group-of-four Track B pooling variant (S7cG4) against exact S7c. Pre-registered in comparisons.md.
Usage: python benchmark/score_g4.py > benchmark/score_g4.txt
"""
import sys
from pathlib import Path
import numpy as np
from scipy.special import log_softmax as ls
from safetensors.numpy import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

TAU = 0.2
pri = load_file(str(B.ROOT / 'submission_02' / 'bundle_s7c' / 'weights' / 'priors.safetensors'))
c = B.components()
lang = (c['lang_stack'] - TAU * pri['log_prior_language']).argmax(1)
yc = B.Y_CAT.argmax(1)


def load(key, field):
    z = np.zeros((len(yc), 17), 'f')
    for f in range(5):
        d = np.load(B.ROOT / 'trackb' / f'g4_{key.format(f)}.npz')
        va = B.FOLD == f
        assert list(d['ids']) == list(B.F.Id[va])
        z[va] = d[field]
    return z[:, 5:]


mil = ['mil_{}_42', 'mil_{}_44', 'mil_{}_45']
abs_ = ['milabs_{}_42', 'milabs_{}_44']
tb_all = np.mean([ls(load(k, 'all'), 1) for k in mil], 0)
ab_all = np.mean([ls(load(k, 'all'), 1) for k in abs_], 0)
tb_g4 = np.mean([ls(load(k, 'g4'), 1) for k in mil], 0)
ab_g4 = np.mean([ls(load(k, 'g4'), 1) for k in abs_], 0)
s7 = ((c['dsp_aug12'] + c['tb_x3'] + c['tb_abs2']) / 3 - TAU * pri['log_prior_category']).argmax(1)
s7_re = ((c['dsp_aug12'] + tb_all + ab_all) / 3 - TAU * pri['log_prior_category']).argmax(1)
g4 = ((c['dsp_aug12'] + tb_g4 + ab_g4) / 3 - TAU * pri['log_prior_category']).argmax(1)
print(f'reproduction: S7c rebuilt from re-encoded all-crop logits equals saved S7c predictions on {int((s7_re == s7).sum())}/{len(s7)} clips; '
      f'max |tb_x3 diff| {np.abs(tb_all - c["tb_x3"]).max():.2e}, max |tb_abs2 diff| {np.abs(ab_all - c["tb_abs2"]).max():.2e}')
a, b = B.score(lang, s7), B.score(lang, g4)
print(f'S7c   total {a[0]:.4f} lang {a[1]:.4f} cat {a[2]:.4f}')
print(f'S7cG4 total {b[0]:.4f} lang {b[1]:.4f} cat {b[2]:.4f}')
fg = [B.score(lang, g4, np.flatnonzero(B.FOLD == f))[0] - B.score(lang, s7, np.flatnonzero(B.FOLD == f))[0] for f in range(5)]
pf = [(B.score(lang, s7, np.flatnonzero(B.FOLD == f))[0], B.score(lang, g4, np.flatnonzero(B.FOLD == f))[0]) for f in range(5)]
m, lo, hi, pr = B.paired((lang, s7), (lang, g4))
rare = [B.CATS.index(x) for x in ['comedy', 'travel_events', 'autos_vehicles', 'howto_style']]
rg = sorted(set(B.GROUP[np.isin(yc, rare)]))
keep = np.flatnonzero(~np.isin(B.GROUP, rg))
dr = B.score(lang, g4, keep)[0] - B.score(lang, s7, keep)[0]
print('per fold S7c -> S7cG4: ' + '; '.join(f'f{f} {x:.4f} -> {y:.4f} ({y - x:+.4f})' for f, (x, y) in enumerate(pf)) + f'  [{sum(g > 0 for g in fg)}/5 up]')
print(f'pooled delta {b[0] - a[0]:+.4f}; paired group bootstrap (1000) {m:+.4f} [{lo:+.4f}, {hi:+.4f}] P(gain>0) {pr:.3f}')
print(f'without the {len(rg)} rare-category groups: {dr:+.4f}; category changes {int((g4 != s7).sum())}')
L = B.ROOT / 'grouped_02' / 'lengths.npy'
n = np.load(L)
ncrop = np.array([len(np.unique(np.r_[np.arange(0, max(x - 500, 0), 250), max(x - 500, 0)])) for x in n])
q = np.percentile(ncrop, [33.3, 66.7])
print(f'crop counts: min {ncrop.min()} median {int(np.median(ncrop))} max {ncrop.max()}; clips with < 4 crops {int((ncrop < 4).sum())}')
for name, sel in [(f'short (<= {int(q[0])} crops)', ncrop <= q[0]), (f'middle', (ncrop > q[0]) & (ncrop <= q[1])), (f'long (> {int(q[1])} crops)', ncrop > q[1])]:
    r = np.flatnonzero(sel)
    print(f'  {name:22s} n {len(r):4d}: S7c {B.score(lang, s7, r)[0]:.4f} -> {B.score(lang, g4, r)[0]:.4f} '
          f'({B.score(lang, g4, r)[0] - B.score(lang, s7, r)[0]:+.4f}); correct cat {int((s7[r] == yc[r]).sum())} -> {int((g4[r] == yc[r]).sum())}')
ok = (b[0] - a[0]) >= .010 and sum(g > 0 for g in fg) >= 4 and pr >= .85 and dr > 0
print(f'GATE: {"PASS" if ok else "FAIL"}')
