"""Per-clip test logits from the Track B MIL fold models (mean over folds).
Usage: python test_logits.py <csv> <data_root> <weights_dir> <out.npz>
Weights: mil_{f}_42.safetensors, f=0..4.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'submission_01' / 'bundle'))
from audio_model import extract, np, csv, ThreadPoolExecutor, torch
from safetensors.torch import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import milnet as tb

csv_path, data, wd, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
dev = 'cuda'
nets = []
for f in range(5):
    net = tb.MIL()
    net.load_state_dict(load_file(str(wd / f'mil_{f}_42.safetensors')))
    nets.append(net.to(dev).eval())
T = tb.T
rows = list(csv.DictReader(open(csv_path, encoding='utf-8-sig')))
ids, out, ok = [], [], []
with ThreadPoolExecutor(4) as pool, torch.inference_mode():
    for r, item in zip(rows, pool.map(extract, [data / r['audio_path'] for r in rows])):
        ids.append(r['Id'])
        if item is None:
            ok.append(False); out.append(np.full(17, np.nan, 'f')); continue
        m = item[0]
        if len(m) < T:
            m = np.pad(m, ((0, T - len(m)), (0, 0)), mode='wrap')
        last = len(m) - T
        st = np.unique(np.r_[np.arange(0, last, 250), last])
        x = torch.from_numpy(m[st[:, None] + np.arange(T)]).to(dev).transpose(1, 2).float() / 7 - 18.5
        x = tb.front(x)
        res = []
        for net in nets:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v = net.crops(x)
            zc, zl = net.pool(v.float(), [len(st)])
            res.append(np.r_[zl[0].cpu().numpy(), zc[0].cpu().numpy()])
        out.append(np.mean(res, 0).astype('f')); ok.append(True)
np.savez(dest, ids=np.array(ids), ok=np.array(ok), logits=np.stack(out))
print('saved', dest, len(ids), 'fallback', ok.count(False))
