"""Paired grouped-CV: DSP MLP trained on original features vs original+augmented.
Same folds (grouped_01/folds.csv), same recipe as submission_01 DSP MLP
(audio_model.fit, seeds 42/43/44). Validation always uses original features.
Writes aug_dsp/oof_<arm>.npz and prints pooled macro-F1.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'submission_01' / 'bundle'))
from audio_model import fit, LANG, CATS, N, torch, np
import csv
from sklearn.metrics import f1_score

torch.set_num_threads(4)
rows = list(csv.DictReader((ROOT / 'grouped_01' / 'folds.csv').open()))
fold = np.array([int(r['fold']) for r in rows])
y = torch.tensor([[LANG.index(r['language']), CATS.index(r['categories'])] for r in rows])
a = np.load(HERE / 'features.npz')
assert list(a['ids']) == [r['Id'] for r in rows]
X = a['X']  # n, 1+A, d
n, V, d = X.shape


def run(arm):
    oof = np.zeros((n, 17), 'f')
    for f in range(5):
        tr, va = fold != f, fold == f
        base = X[tr, 0]
        mean, scale = base.mean(0), base.std(0).clip(min=1e-6)
        if arm == 'orig':
            xt, yt = X[tr, 0], y[tr]
        else:
            xt = X[tr].reshape(-1, d)
            yt = y[tr].repeat_interleave(V, 0)
        zt = torch.from_numpy(((xt - mean) / scale).clip(-6, 6).astype('f'))
        zv = torch.from_numpy(((X[va, 0] - mean) / scale).clip(-6, 6).astype('f'))
        logits = []
        for seed in (42, 43, 44):
            net = fit(zt, yt, seed)
            with torch.no_grad():
                logits.append(net(zv))
        oof[va] = torch.stack(logits).mean(0).numpy()
        print(arm, 'fold', f, 'done', flush=True)
    np.savez(HERE / f'oof_{arm}.npz', logits=oof)
    l = f1_score(y[:, 0], oof[:, :N].argmax(1), average='macro')
    k = f1_score(y[:, 1], oof[:, N:].argmax(1), average='macro')
    print(arm, 'pooled language', round(l, 4), 'category', round(k, 4), 'weighted', round(.4 * l + .6 * k, 4), flush=True)
    per = f1_score(y[:, 1], oof[:, N:].argmax(1), average=None, labels=range(12), zero_division=0)
    print(arm, 'per-category', dict(zip(CATS, per.round(3))), flush=True)


if __name__ == '__main__':
    for arm in sys.argv[1:] or ['orig', 'aug']:
        run(arm)
