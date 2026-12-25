"""Read only completed fold-0 logits. Never interact with the trainer."""
from common import *
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
from safetensors import safe_open
import json

def measure(a,arm,seed):
    ix=fold==0
    z=a[ix]
    assert z.shape==(623,5) and np.isfinite(z).all()
    pred=z.argmax(1)
    actual=y[ix]
    f1=f1_score(actual,pred,labels=np.arange(5),average=None,zero_division=0)
    cm=confusion_matrix(actual,pred,labels=np.arange(5))
    f1_macro=f1_score(actual,pred,average='macro')
    den=cm.sum(0)+cm.sum(1)
    np.testing.assert_allclose((2*np.diag(cm)[den>0]/den[den>0]).mean(),f1_macro)
    metrics=dict(front=arm,seed=seed,step=20000,language_f1=f1_macro,
                 big3=f1[[0,1,3]].mean(),**dict(zip(lang,f1)))
    return metrics,[dict(front=arm,seed=seed,truth=l,**dict(zip(lang,row))) for l,row in zip(lang,cm)]

def ready(arm,seed):
    key=f'{arm}_0_{seed}'
    return (R/(key+'.json')).exists() and (R/(key+'.npz')).exists()

def report():
    guard()
    metrics,matrices=[],[]
    for arm in ['logmel','pcen']:
        values=[]
        for seed in [42,43]:
            if not ready(arm,seed): continue
            key=f'{arm}_0_{seed}'
            meta=json.loads((R/(key+'.json')).read_text())
            assert meta['steps']==20000 and meta['fold']==0 and meta['seed']==seed
            with safe_open(str(R/(key+'.safetensors')),framework='numpy') as weights:
                assert weights.get_tensor('l.weight').shape==(5,384)
            with np.load(R/(key+'.npz')) as a:
                assert np.array_equal(ids,a['ids'])
                v=a['language']
            values.append(v)
            row,cm=measure(v,arm,seed)
            metrics.append(row)
            matrices.extend(cm)
        if len(values)==2:
            row,cm=measure(np.mean(values,axis=0),arm,'mean_logits')
            metrics.append(row)
            matrices.extend(cm)
    df=pd.DataFrame(metrics)
    df.to_csv(R/'fold0.csv',index=False)
    pd.DataFrame(matrices).to_csv(R/'fold0_confusions.csv',index=False)
    log(df.round(5).to_string(index=False))

if __name__=='__main__':
    log('fold 0 support',dict(zip(lang,np.bincount(y[fold==0]))))
    for seed in (42,43):
        for arm in ('logmel','pcen'):
            while not ready(arm,seed):
                time.sleep(3)
            report()
        log('pair complete',seed)
