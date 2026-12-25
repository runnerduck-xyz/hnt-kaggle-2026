import sys, subprocess, hashlib, zipfile, os
from pathlib import Path
import pandas as pd
from scratch_eval import ResNet,n_params
out=Path('results')
assert hashlib.md5(Path('src/scratch_eval.py').read_bytes()).hexdigest()=='171e8c9701d814098e6a024e5f63a25d'
jobs=[
('cx_s8f_oe_224_e80','fresh',1,[32,64,128,256]),
('cx_s12_oe_224_wide','std',0,[40,80,160,320])]
def call(args,path):
    print(*args,flush=True)
    with path.open('a') as f,subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
        for line in p.stdout:
            f.write(line)
            f.flush()
            if not line.startswith('cx_'):print(line,end='',flush=True)
        if p.wait():raise RuntimeError(str(path))
for run,hold,seed,widths in jobs:
    tag=f'{run}_{hold}_s{seed}'
    count=n_params(ResNet(14,widths=widths))
    print(tag,count,flush=True)
    assert count<=5000000
    try:
        if not (out/f'raw_{tag}.csv').exists():
            call([sys.executable,'-u','src/scratch_eval.py','--run',run,'--loss','ce','--oe','0.5','--size','224','--epochs','80','--holdouts',hold,'--seed',str(seed),'--widths',*map(str,widths)],out/f'log_colab_{run}.txt')
        assert len(list(out.glob(tag+'_*.npz')))==7
        call([sys.executable,'-u','src/rescore.py',tag],out/f'log_rescore_{run}.txt')
        df=pd.read_csv(out/f'rescore_{tag}.csv')
        assert df.split.nunique()==7
        g=df[~df.method.str.contains('knn')].groupby(['method','policy','q']).agg(mean=('score','mean'),worst=('score','min'),K=('K','mean'),U=('U','mean'),auc=('auroc','mean'),acc=('closed_acc','mean')).reset_index()
        g.to_csv(out/f'summary_{tag}.csv',index=False)
        print('Fixed comparison',tag,g.query("method=='rel_maha' and q==0.84").to_string(index=False),flush=True)
        if hold=='std':print(g.loc[g.groupby('policy')['mean'].idxmax()].to_string(index=False),flush=True)
        archive=out/f'{tag}.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in out.glob('*'+run+'*'):
                if p.suffix in ['.txt','.csv','.npz']:z.write(p,p.name)
        print('Complete',tag,hashlib.sha256(archive.read_bytes()).hexdigest(),flush=True)
    except Exception as e:
        print('Failed',tag,repr(e),flush=True)
