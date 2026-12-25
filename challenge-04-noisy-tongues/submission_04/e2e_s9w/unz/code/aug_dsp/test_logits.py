"""Per-clip test logits from the augmented DSP MLPs. Usage: python test_logits.py <csv> <data_root> <weights_dir> <out.npz>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'submission_01' / 'bundle'))
from audio_model import extract, model, N, torch, np, csv, ThreadPoolExecutor
from safetensors.torch import load_file
csv_path, data, wd, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
prefix = sys.argv[5] if len(sys.argv) > 5 else 'dspaug'
mlps = []
for i in range(3):
    st = load_file(str(wd / f'{prefix}{i}.safetensors'))
    mean, scale = st.pop('mean'), st.pop('scale')
    m = model(len(mean)); m.load_state_dict(st); mlps.append((m.eval(), mean, scale))
rows = list(csv.DictReader(open(csv_path, encoding='utf-8-sig')))
ids, out, ok = [], [], []
with ThreadPoolExecutor(4) as pool, torch.inference_mode():
    for r, item in zip(rows, pool.map(extract, [data / r['audio_path'] for r in rows])):
        ids.append(r['Id'])
        if item is None:
            ok.append(False); out.append(np.full(17, np.nan, 'f')); continue
        d = torch.from_numpy(item[1])
        out.append(torch.stack([m(((d - mu) / sc).clamp(-6, 6)[None])[0] for m, mu, sc in mlps]).mean(0).numpy())
        ok.append(True)
np.savez(dest, ids=np.array(ids), ok=np.array(ok), logits=np.stack(out))
print('saved', dest, len(ids), 'fallback', ok.count(False))
