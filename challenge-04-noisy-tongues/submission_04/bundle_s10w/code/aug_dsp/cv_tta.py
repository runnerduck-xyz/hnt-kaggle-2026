"""Grouped-CV: DSP-aug MLP, validation with TTA (mean logits over original + augmented views of the held-out clip).
Usage: python cv_tta.py <features.npz> [<more.npz> ...]  (views concatenated)"""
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
parts = [np.load(HERE / p)['X'] for p in sys.argv[1:]]
X = np.concatenate([parts[0]] + [p[:, 1:] for p in parts[1:]], 1)
n, V, d = X.shape
print('views', V, flush=True)
noTTA, TTA = np.zeros((n, 17), 'f'), np.zeros((n, 17), 'f')
for f in range(5):
    tr, va = fold != f, fold == f
    mean, scale = X[tr, 0].mean(0), X[tr, 0].std(0).clip(min=1e-6)
    zt = torch.from_numpy(((X[tr].reshape(-1, d) - mean) / scale).clip(-6, 6).astype('f'))
    zv = torch.from_numpy(((X[va] - mean) / scale).clip(-6, 6).astype('f'))
    a, b = [], []
    for seed in (42, 43, 44):
        net = fit(zt, y[tr].repeat_interleave(V, 0), seed)
        with torch.no_grad():
            out = net(zv.reshape(-1, d)).reshape(zv.shape[0], V, -1)
        a.append(out[:, 0]); b.append(out.mean(1))
    noTTA[va] = torch.stack(a).mean(0).numpy(); TTA[va] = torch.stack(b).mean(0).numpy()
tag = '+'.join(sys.argv[1:])
np.savez(HERE / f'oof_tta_{V}.npz', noTTA=noTTA, TTA=TTA)
for name, z in (('noTTA', noTTA), ('TTA', TTA)):
    l = f1_score(y[:, 0], z[:, :N].argmax(1), average='macro'); k = f1_score(y[:, 1], z[:, N:].argmax(1), average='macro')
    print(tag, V, name, 'language', round(l, 4), 'category', round(k, 4), 'weighted', round(.4 * l + .6 * k, 4), flush=True)
