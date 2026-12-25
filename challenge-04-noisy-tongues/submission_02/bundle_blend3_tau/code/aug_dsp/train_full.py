"""Train full-data DSP MLPs (seeds 42/43/44) on original + augmented features.
Saves aug_dsp/dspaug{i}.safetensors in submission_01 dsp format (state + mean + scale)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'submission_01' / 'bundle'))
from audio_model import fit, LANG, CATS, torch, np
import csv
from safetensors.torch import save_file
torch.set_num_threads(4)
rows = list(csv.DictReader((ROOT / 'grouped_01' / 'folds.csv').open()))
y = torch.tensor([[LANG.index(r['language']), CATS.index(r['categories'])] for r in rows])
# Usage: python train_full.py [features.npz ...] [--prefix=dspaug]; views of later files are appended.
args = [a for a in sys.argv[1:] if not a.startswith('--prefix=')]
prefix = ([a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--prefix=')] or ['dspaug'])[0]
parts = [np.load(HERE / p)['X'] for p in (args or ['features.npz'])]
X = np.concatenate([parts[0]] + [p[:, 1:] for p in parts[1:]], 1)
n, V, d = X.shape
mean, scale = X[:, 0].mean(0), X[:, 0].std(0).clip(min=1e-6)
z = torch.from_numpy(((X.reshape(-1, d) - mean) / scale).clip(-6, 6).astype('f'))
for i, seed in enumerate((42, 43, 44)):
    net = fit(z, y.repeat_interleave(V, 0), seed)
    st = {k: v.contiguous() for k, v in net.state_dict().items()}
    st['mean'] = torch.from_numpy(mean.astype('f'))
    st['scale'] = torch.from_numpy(scale.astype('f'))
    save_file(st, str(HERE / f'{prefix}{i}.safetensors'))
    print('saved', i, flush=True)
