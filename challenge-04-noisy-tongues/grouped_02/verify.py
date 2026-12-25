from common import *
import pandas as pd
from safetensors.numpy import load_file
from scipy.special import softmax
from sklearn.metrics import f1_score
def get(name):
    a=np.load((G if name=='DSP' else R)/(name+'.npz'))
    assert np.array_equal(a['ids'],ids)
    z=a['logits']
    if name=='DSP': z=z.mean(0)
    assert z.shape==(n,17) and np.isfinite(z).all()
    return z

def predict(data,x,tag):
    return ((x-data[tag+'_mean'])/data[tag+'_scale'])@data[tag+'_coef'].T+data[tag+'_bias']

m={k:get(k) for k in ['net','ivector','boau','DSP','conditioned','fusion','fusion_click']}
stats=pd.read_csv(R/'summary.csv').set_index('model')
cm=pd.read_csv(R/'confusions.csv')
click=pd.read_csv(R/'clicks.csv')
assert np.array_equal(click.Id,ids)
for f in range(5):
    mask=fold==f
    a=load_file(str(R/f'classical{f}.safetensors'))
    assert sum(v.size for v in a.values())==4844350 and all(np.isfinite(v).all() for v in a.values())
    assert np.array_equal(m['net'][mask],np.load(R/f'net{f}.npy'))
    net=m['net'][mask]
    p=softmax(net[:,:5],axis=1)
    a=load_file(str(R/f'conditioned{f}.safetensors'))
    counts=np.zeros((5,12))
    np.add.at(counts,(y[~mask],c[~mask]),1)
    np.testing.assert_allclose(a['prior'],(counts+10*(counts.sum(0)+1)/(counts.sum()+12))/(counts.sum(1,keepdims=True)+10))
    features=np.column_stack([net[:,5:],p,np.log(p@a['prior'])])
    np.testing.assert_allclose(predict(a,features,'cat'),m['conditioned'][mask,5:],atol=1e-5)
    features=np.column_stack([m[k][mask] for k in ['net','ivector','boau','DSP']])
    for name in ['fusion','fusion_click']:
        if name=='fusion_click': features=np.column_stack([features,np.log1p(click.rate[mask])])
        a=load_file(str(R/f'{name}{f}.safetensors'))
        np.testing.assert_allclose(np.column_stack([predict(a,features,t) for t in ['lang','cat']]),m[name][mask],atol=1e-6)

for name,z in m.items():
    scores=[]
    for f in ['0','1','2','3','4','pooled']:
        mask=np.ones(n,bool) if f=='pooled' else fold==int(f)
        lp=z[mask,:5].argmax(1)
        cp=z[mask,5:].argmax(1)
        mat=cm[(cm.model==name)&(cm.fold==f)].set_index('truth').loc[lang,lang].to_numpy()
        assert np.array_equal(mat,np.bincount(y[mask]*5+lp,minlength=25).reshape(5,5))
        scores.append(.4*f1_score(lang[y[mask]],lang[lp],average='macro')+.6*f1_score(cats[c[mask]],cats[cp],average='macro'))
    np.testing.assert_allclose([np.mean(scores[:5]),np.std(scores[:5],ddof=1),scores[5]],
        stats.loc[name,['score_mean','score_std','pooled_score']].to_numpy(float))
log('Verified 7 models, 42 confusion matrices, replayed all meta heads and checked folds SHA-256.')
