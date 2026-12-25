"""Independent check of pooled metrics from saved held-out predictions."""
import pandas as pd
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent
oof = pd.read_csv(root/'oof.csv')
scores = pd.read_csv(root/'scores.csv')
assert len(oof)==3116 and oof.Id.is_unique and oof.fold.nunique()==5

def macro(true, pred):
    # Every training example and prediction in this experiment has one category.
    values = set(true)|set(pred)
    return np.mean([2*((true==v)&(pred==v)).sum()/((true==v).sum()+(pred==v).sum())
                    for v in values])

for mode in ['baseline','denoised']:
    a,b = [macro(oof[c],oof[mode+'_'+c]) for c in ['language','categories']]
    saved = scores[(scores['mode']==mode)&(scores.fold=='pooled')].iloc[0]
    np.testing.assert_allclose([a,b,.4*a+.6*b],saved[['language','categories','weighted']].astype(float))
    print(mode, a,b,.4*a+.6*b)
print(scores.pivot(index='fold',columns='mode',values='weighted'))
