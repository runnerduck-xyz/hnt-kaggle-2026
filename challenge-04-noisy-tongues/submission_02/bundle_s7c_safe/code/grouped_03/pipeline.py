"""Follow an already launched GPU job, or resume missing model/fold pairs."""
from common import *
from datetime import datetime,timezone
import json,subprocess,psutil
from category import process
from evaluate import evaluate,collect

def launch(optional,retry=False):
    path=R/('optional.log' if optional else 'resume.log')
    cmd=[sys.executable,'-u',str(R/'train.py')]+(['--cnn'] if optional else [])
    log('launch',cmd,'retry',retry)
    with path.open('a') as out:
        return subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT)

def alive(p):
    if isinstance(p,subprocess.Popen): return p.poll() is None
    return p is not None and p.is_running()

def watch(proc,optional):
    keys=[(a,f,s) for s in (42,43) for f in range(5) for a in (['cnn'] if optional else ['logmel','pcen'])]
    retries=0
    done=set()
    while True:
        for arm,f,s in keys:
            key=f'{arm}_{f}_{s}'
            if key in done or not (R/(key+'.json')).exists(): continue
            guard()
            meta=json.loads((R/(key+'.json')).read_text())
            assert meta['steps']==20000 and meta['seed']==s and meta['fold']==f
            if not optional: process(arm,f,s)
            done.add(key)
            log('ready',len(done),len(keys),key)
        if len(done)==len(keys): break
        if not alive(proc):
            if retries>=2: raise RuntimeError('GPU training interrupted twice. See GPU logs.')
            proc=launch(optional,retries>0)
            retries+=1
        time.sleep(10)
    while alive(proc): time.sleep(2)
    return [json.loads((R/(key+'.json')).read_text()) for key in sorted(done)]

def record(optional,meta):
    guard()
    folder=R/('extended' if optional else 'required')
    summary=evaluate(folder,*collect(optional))
    total=sum(v['training_seconds']+v['embedding_seconds'] for v in meta)
    import pandas as pd
    pd.DataFrame(meta).to_csv(folder/'runtime.csv',index=False)
    row=summary.loc['stack']
    title='optional CNN extension' if optional else 'required arms'
    text=f"""
### grouped_03 {title} — automated results

Primary pooled weighted F1 {row.pooled_weighted:.4f}, language {row.pooled_language:.4f}, category {row.pooled_category:.4f}. Pooled big-three {row.pooled_big3:.4f}, es {row.pooled_es:.4f}, zu {row.pooled_zu:.4f}. Fold mean {row.weighted_mean:.4f} ± {row.weighted_std:.4f}. Nested rare-bias diagnostic {summary.loc['stack_bias','pooled_weighted']:.4f}. Seeds 42/43, 20,000 updates per network, GPU elapsed {total:.1f} seconds including embedding for {len(meta)} network fits. [Metrics, counts and confusion matrices](grouped_03/{folder.name}/report.md) and [individual timings](grouped_03/{folder.name}/runtime.csv). Selection and independent review pending.
"""
    (folder/'result.md').write_text(text,encoding='utf8')
    if '### grouped_03 '+title+' — automated results' not in (R.parent/'comparisons.md').read_text(encoding='utf8'):
        with (R.parent/'comparisons.md').open('a',encoding='utf8') as out: out.write(text)
    log(text)
    return total

if __name__=='__main__':
    p=None
    if len(sys.argv)>1:
        p=psutil.Process(int(sys.argv[1]))
        assert any(arg.replace(chr(92),'/').endswith('grouped_03/train.py') for arg in p.cmdline())
    log('monitor',p)
    meta=watch(p,False)
    total=record(False,meta)
    budget=(datetime(2026,12,19,9,30,tzinfo=timezone.utc)-datetime.now(timezone.utc)).total_seconds()
    projection=1.25*max(total/2,10*max(m['training_seconds']+m['embedding_seconds'] for m in meta))
    log('optional CNN projected seconds including margin',projection,'available',budget)
    # FORCE_CNN=1 (set by train.sh) always trains the CNN arm used by the submitted stack.
    if os.environ.get('FORCE_CNN')=='1' or projection<budget or (R/'cnn_4_43.json').exists():
        extra=watch(None,True)
        record(True,meta+extra)
    else:
        log('optional CNN skipped for GPU budget')
    log('complete')
