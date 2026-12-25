import os,sys,time,hashlib,csv
from pathlib import Path
for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
R=Path(__file__).resolve().parent
G=R.parent/'grouped_01'
start=time.perf_counter()
def guard():
    assert 'No test leakage' in (R.parent/'RULES_GUARD.md').read_text(encoding='utf-8')
    assert hashlib.sha256((G/'folds.csv').read_bytes()).hexdigest()=='b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab'
guard()
rows=list(csv.DictReader((G/'folds.csv').open()))
ids=np.array([r['Id'] for r in rows])
paths=[R.parent/'data'/r['audio_path'] for r in rows]
assert all(p.parent==R.parent/'data/train' for p in paths)
fold=np.array([int(r['fold']) for r in rows])
lang,y=np.unique([r['language'] for r in rows],return_inverse=True)
cats,c=np.unique([r['categories'] for r in rows],return_inverse=True)
n=len(ids)
def log(*args):
    print(time.strftime('%H:%M:%S'),round(time.perf_counter()-start,2),*args,flush=True)
log(sys.argv,'seed 42')
def save(name,z):
    assert z.shape==(n,17) and np.isfinite(z).all()
    np.savez(R/(name+'.npz'),ids=ids,logits=z,fold=fold)
    log(name,'saved')
