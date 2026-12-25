"""Audit the artifacts without calling the training or scoring functions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
r=Path(__file__).resolve().parent
d=pd.read_csv(r/'folds.csv')
train=pd.read_csv(r.parent/'data/train.csv')
assert set(train.Id)-set(d.Id)=={'train_1443','train_2005','train_2088'}
assert len(d)==3113 and d.Id.is_unique and d.group.nunique()==600
assert d.groupby('group')[['fold','language','categories']].nunique().max().max()==1
assert d[train.columns].equals(train[train.Id.isin(d.Id)].reset_index(drop=True))
scores=pd.read_csv(r/'scores.csv')
assert len(scores)==60
summary=pd.read_csv(r/'summary.csv')
models=['N1','N2','N3','CMN','DSP','CNN']
for name in models:
    a=np.load(r/(name+'.npz'))
    assert np.array_equal(a['ids'],d.Id)
    assert a['logits'].shape==(len(a['seeds']),len(d),17)
    logits=a['logits'].mean(0)
    if name=='N3':
        for source,s in [('N2',slice(0,5)),('N1',slice(5,None))]:
            assert np.array_equal(a['logits'][:,:,s],np.load(r/(source+'.npz'))['logits'][:,:,s])
    for setting in ['raw','adjusted']:
        z=logits if setting=='raw' else logits+np.load(r/(name+'_bias.npy'))[d.fold]
        l=np.sort(d.language.unique())[z[:,:5].argmax(1)]
        c=np.sort(d.categories.unique())[z[:,5:].argmax(1)]
        values=[]
        for f in range(5):
            ix=d.fold==f
            lang=f1_score(d.language[ix],l[ix],average='macro')
            cat=f1_score(d.categories[ix],c[ix],average='macro')
            weighted=.4*lang+.6*cat
            values.append(weighted)
            row=scores.query('model==@name and setting==@setting and fold==@f').iloc[0]
            np.testing.assert_allclose([lang,cat,weighted],[row.language,row.categories,row.weighted])
        m=summary.query('model==@name and setting==@setting').iloc[0]
        np.testing.assert_allclose([np.mean(values),np.std(values,ddof=1)],[m.weighted_mean,m.weighted_sd])
print('Verified 60 fold scores, shared group isolation, N3 fusion and 12 summaries.')
