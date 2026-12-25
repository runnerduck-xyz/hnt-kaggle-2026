"""Assemble submission variants from per-model test logits (infer.py output).

Per fold f: language = per-class stacker (grouped_03/extended/language_f) over
seed-averaged logmel/pcen/cnn logits of fold-f networks; category from DSP
(submission_01 full-data MLPs) or the category stacker. Fold outputs are
averaged. Optional rare-class language bias = mean of the five fitted biases.

Usage: python assemble.py <infer.npz> <variant> <out.csv>
variants: stack_dsp | stack_dsp_lbias | stack_stack | stack_stack_bias | stack_dspaug | stack_dspaug_lbias
stack_blend: 4th arg aug npz, 5th arg Track B npz (trackb/test_logits.py).
stack_blend3_tau: stack_blend3 members, mean log-softmax, minus 0.2 * log class prior on both heads (weights/priors.safetensors).
stack_blend3: as stack_blend plus 6th arg absolute-level Track B npz (equal three-way sum).
stack_dspaug* need a 4th arg: aug_dsp/test_logits.py output npz (same Id order).
"""
import sys, csv
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / 'grouped_03' / 'extended'
import os
WD = Path(os.environ['SUB02_WEIGHTS']) if os.environ.get('SUB02_WEIGHTS') else None
LANG = 'ar en es fr zu'.split()
CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
        'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()


def parts(path):
    a = np.load(path)
    keys = [str(k) for k in a['keys']]
    M, ok, ids = a['M'], a['ok'], a['ids']
    off, p = {}, 0
    for k in keys:
        w = 12 if k == 'dsp' or k.startswith("('cat'") else 5
        off[k] = slice(p, p + w)
        p += w
    assert p == M.shape[1]
    get = lambda k: M[:, off[k]]
    return ids, ok, get


ES_BIAS = 1.5
NEWS_BIAS = 1.0
TAU = 0.2


def build(path, variant, aug=None):
    ids, ok, get = parts(path)
    lang_f, cat_f, lb, cb = [], [], [], []
    for f in range(5):
        Lw = load_file(str(WD / f'stack_language_{f}.safetensors' if WD else E / f'language_{f}.safetensors'))
        Cw = load_file(str(WD / f'stack_category_{f}.safetensors' if WD else E / f'category_{f}.safetensors'))
        Lx = np.stack([np.mean([get(str(('lang', arm, f, s))) for s in (42, 43)], 0) for arm in ('logmel', 'pcen', 'cnn')], 2)
        Cx = np.stack([np.mean([get(str(('cat', arm, f, s))) for s in (42, 43)], 0) for arm in ('logmel', 'pcen')] + [get('dsp')], 2)
        lang_f.append((Lx * Lw['weights']).sum(2))
        cat_f.append((Cx * Cw['weights']).sum(2))
        lb.append(Lw['bias'])
        cb.append(Cw['bias'])
    lang = np.mean(lang_f, 0)
    cat = get('dsp') if variant.startswith('stack_dsp') else np.mean(cat_f, 0)
    if variant.startswith('stack_dspaug'):
        a = np.load(aug)
        assert list(a['ids']) == list(ids) and np.array_equal(a['ok'], ok)
        cat = a['logits'][:, 5:]
    if variant.startswith('stack_blend'):
        # category = equal-weight mean of log-softmax(augmented DSP) and log-softmax(Track B); weights fixed a priori
        from scipy.special import log_softmax
        a = np.load(aug)
        tb = np.load(os.environ.get('TRACKB_NPZ') or sys.argv[5])
        assert list(a['ids']) == list(ids) and list(tb['ids']) == list(ids) and np.array_equal(a['ok'], ok) and np.array_equal(tb['ok'], ok)
        cat = .5 * log_softmax(a['logits'][:, 5:], 1) + .5 * log_softmax(tb['logits'][:, 5:], 1)
        if variant == 'stack_blend3':
            # S6: third equal member, absolute-level Track B (6th arg)
            ab = np.load(sys.argv[6])
            assert list(ab['ids']) == list(ids) and np.array_equal(ab['ok'], ok)
            cat = cat + .5 * log_softmax(ab['logits'][:, 5:], 1)
    if variant in ('stack_blend3_tau', 'stack_blend3_tau_es', 'stack_blend3_tau_es_news'):
        # S7: S6 blend plus post-hoc logit adjustment, tau = 0.2 on both heads (picked by nested grouped CV)
        from scipy.special import log_softmax
        from safetensors.numpy import load_file as _lf
        a = np.load(aug); tb = np.load(sys.argv[5]); ab = np.load(sys.argv[6])
        for d in (a, tb, ab):
            assert list(d['ids']) == list(ids) and np.array_equal(d['ok'], ok)
        cat = (log_softmax(a['logits'][:, 5:], 1) + log_softmax(tb['logits'][:, 5:], 1) + log_softmax(ab['logits'][:, 5:], 1)) / 3
        pri = _lf(str(Path(os.environ.get('SUB02_WEIGHTS') or Path(__file__).resolve().parent) / 'priors.safetensors'))
        cat = cat - TAU * pri['log_prior_category']
        lang = lang - TAU * pri['log_prior_language']
        if variant == 'stack_blend3_tau_es_news':
            # S10n: S8 plus a fixed +1.0 on the news_politics category score (grouped OOF: 5/5 folds up, +.0058, news predictions 83 -> 135 vs 113 true)
            cat = cat.copy(); cat[:, CATS.index('news_politics')] += NEWS_BIAS
        if variant in ('stack_blend3_tau_es', 'stack_blend3_tau_es_news'):
            # S8: fixed +1.5 on the Spanish language score after the prior correction (picked on grouped OOF: es F1 .364 -> .500)
            lang = lang.copy(); lang[:, LANG.index('es')] += ES_BIAS
    if variant in ('stack_dsp_lbias', 'stack_stack_bias', 'stack_dspaug_lbias'):
        lang = lang + np.mean(lb, 0)
    if variant == 'stack_stack_bias':
        cat = cat + np.mean(cb, 0)
    return ids, ok, lang, cat


if __name__ == '__main__':
    path, variant, dest = sys.argv[1:4]
    ids, ok, lang, cat = build(path, variant, sys.argv[4] if len(sys.argv) > 4 else None)
    with open(dest, 'w', newline='', encoding='utf8') as fp:
        w = csv.writer(fp, lineterminator='\n')
        w.writerow(['Id', 'language', 'categories'])
        for i, good, l, k in zip(ids, ok, lang, cat):
            if not good:
                w.writerow([i, 'ar', 'education'])
            else:
                w.writerow([i, LANG[int(np.argmax(l))], CATS[int(np.argmax(k))]])
    print('wrote', dest, len(ids), 'fallback', int((~ok).sum()))
