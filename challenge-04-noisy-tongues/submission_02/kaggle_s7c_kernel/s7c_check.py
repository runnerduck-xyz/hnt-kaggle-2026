# Private offline end-to-end check of the exact S7c bundle (no submission).
import glob, hashlib, json, os, subprocess, sys, time, zipfile
import pandas as pd
EXPECT = 'c4ddb6a1f1dff58888bcc1ff3510e9a27f55ddd5dcc72f108025c3644cf1e7ba'
bundle = glob.glob('/kaggle/input/**/bundle_s7c.zip.bin', recursive=True)[0]
ref_csv = glob.glob('/kaggle/input/**/sub_blend3_tau.csv', recursive=True)[0]
half_csv = glob.glob('/kaggle/input/**/e2e_half.csv', recursive=True)[0]
test_csv = [p for p in glob.glob('/kaggle/input/**/test.csv', recursive=True) if 'noisy' in p.lower() or os.path.isdir(os.path.join(os.path.dirname(p), 'test'))][0]
data_dir = os.path.dirname(test_csv)
print('inputs', bundle, ref_csv, half_csv, test_csv, flush=True)
import torch
print('torch', torch.__version__, 'cuda available', torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print('gpu', torch.cuda.get_device_name(0), 'bf16 supported', torch.cuda.is_bf16_supported(), flush=True)
h = hashlib.sha256(open(bundle, 'rb').read()).hexdigest()
print('bundle sha256', h, 'matches expected', h == EXPECT, flush=True)
W = '/kaggle/working/bundle'
zipfile.ZipFile(bundle).extractall(W)
print('files', sum(len(f) for _, _, f in os.walk(W)), 'weights', len(os.listdir(W + '/weights')), flush=True)
for m in ['numpy', 'scipy', 'pandas', 'sklearn', 'soundfile', 'psutil', 'torch', 'safetensors']:
    mod = __import__(m); print(m, getattr(mod, '__version__', '?'), flush=True)
res = {'bundle_sha256': h, 'sha_ok': h == EXPECT}
ref = pd.read_csv(ref_csv)
for name, tcsv in [('full', test_csv), ('half', half_csv)]:
    out = f'/kaggle/working/{name}.csv'; log = f'/kaggle/working/{name}.log'
    env = dict(os.environ, DATA_DIR=data_dir, TEST_CSV=tcsv, WEIGHTS_DIR=W + '/weights', OUT_CSV=out)
    t = time.time()
    with open(log, 'w') as fh:
        rc = subprocess.run(['bash', W + '/predict.sh'], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=W).returncode
    secs = round(time.time() - t, 1)
    txt = open(log).read()
    bad = [l for l in txt.splitlines() if any(w in l.lower() for w in ('error', 'warn', 'traceback'))]
    r = {'exit': rc, 'seconds': secs, 'error_lines': len(bad), 'error_sample': bad[:5]}
    if rc == 0:
        o = pd.read_csv(out); q = pd.read_csv(tcsv); b = ref.set_index('Id').loc[o.Id]
        r.update(rows=len(o), ids_match=set(o.Id) == set(q.Id), order_kept=list(o.Id) == list(q.Id),
                 lang_mismatch=int((o.language.values != b.language.values).sum()),
                 cat_mismatch=int((o.categories.values != b.categories.values).sum()))
        if name == 'full':
            r['byte_equal_to_reference'] = open(out, 'rb').read() == open(ref_csv, 'rb').read()
    res[name] = r
    print(name, json.dumps(r), flush=True)
    print(txt[-1500:], flush=True)
json.dump(res, open('/kaggle/working/s7c_check_result.json', 'w'), indent=1)
print('RESULT', json.dumps(res), flush=True)
