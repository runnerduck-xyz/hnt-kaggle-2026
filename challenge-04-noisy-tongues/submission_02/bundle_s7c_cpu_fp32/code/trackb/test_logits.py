"""Per-clip test logits from the Track B MIL fold models (mean over folds).
Usage: python test_logits.py <csv> <data_root> <weights_dir> <out.npz> [keys]
keys: comma list of weight-name patterns, default "mil_{f}_42" (f=0..4 filled in).
Output logits = mean over keys of the per-key fold-mean logits; members holds each key's fold mean.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'submission_01' / 'bundle'))
from audio_model import extract, np, csv, ThreadPoolExecutor, torch
from safetensors.torch import load_file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import milnet as tb

csv_path, data, wd, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
keys = (sys.argv[5] if len(sys.argv) > 5 else 'mil_{f}_42').split(',')
from inference_backend import inference_backend

dev, autocast_bf16 = inference_backend()
print('inference backend', dev, 'bf16' if autocast_bf16 else 'fp32', flush=True)
nets = []
for k in keys:
    for f in range(5):
        net = tb.MIL(160 if k.startswith('milabs') else 80)
        net.load_state_dict(load_file(str(wd / (k.format(f=f) + '.safetensors'))))
        nets.append(net.to(dev).eval())
T = tb.T
rows = list(csv.DictReader(open(csv_path, encoding='utf-8-sig')))
ids, out, ok = [], [], []
with ThreadPoolExecutor(4) as pool, torch.inference_mode():
    for index, (r, item) in enumerate(zip(rows, pool.map(extract, [data / r['audio_path'] for r in rows])), 1):
        if index % 100 == 0:
            print('clip', index, len(rows), flush=True)
        ids.append(r['Id'])
        if item is None:
            ok.append(False); out.append(np.full((len(keys), 17), np.nan, 'f')); continue
        m = item[0]
        if len(m) < T:
            m = np.pad(m, ((0, T - len(m)), (0, 0)), mode='wrap')
        last = len(m) - T
        st = np.unique(np.r_[np.arange(0, last, 250), last])
        x = torch.from_numpy(m[st[:, None] + np.arange(T)]).to(dev).transpose(1, 2).float() / 7 - 18.5
        views = {80: tb.front(x), 160: tb.front_abs(x)}
        res = []
        for net in nets:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=autocast_bf16):
                v = net.crops(views[net.body[0].in_channels])
            zc, zl = net.pool(v.float(), [len(st)])
            res.append(np.r_[zl[0].cpu().numpy(), zc[0].cpu().numpy()])
        out.append(np.reshape(res, (len(keys), 5, 17)).mean(1).astype('f')); ok.append(True)
members = np.stack(out)
np.savez(dest, ids=np.array(ids), ok=np.array(ok), logits=members.mean(1), members=members, keys=np.array(keys))
print('saved', dest, len(ids), 'fallback', ok.count(False))
