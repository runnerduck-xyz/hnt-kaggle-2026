from prepare import R,DATA,np,pd
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.model_selection import StratifiedGroupKFold

dest=R/'folds.csv'
assert not dest.exists()
a=np.load(R/'inputs.npz')
d=pd.read_csv(DATA/'train.csv').set_index('Id').loc[a['ids']].reset_index()
trees=[]
for ix in d.groupby(['language','categories']).indices.values():
    z=linkage(a['fp'][ix],method='average',metric='cosine') if len(ix)>1 else None
    trees.append((ix,z))
merges=np.sort(np.concatenate([z[:,2] for _,z in trees if z is not None]))
threshold=merges[len(d)-601:len(d)-599].mean()
g=np.empty(len(d),int)
offset=0
for ix,z in trees:
    labels=fcluster(z,threshold,criterion='distance') if z is not None else np.ones(1,int)
    g[ix]=labels+offset
    offset+=labels.max()
d['group']=g
for i,(_,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(d,d.language,g)):
    d.loc[va,'fold']=i
d['fold']=d.fold.astype(int)
assert d.groupby('group')[['language','categories','fold']].nunique().max().max()==1
print('distance',threshold,'groups',offset,'largest',d.group.value_counts().max())
print(d.groupby('fold').group.agg(['size','nunique']))
for col in ['language','categories']:
    print(d.groupby(col)[['group','fold']].nunique())
d.to_csv(dest,index=False)
