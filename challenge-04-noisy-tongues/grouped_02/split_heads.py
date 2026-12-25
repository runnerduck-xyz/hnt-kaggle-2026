"""Post-hoc diagnostic using two frozen sets of predictions."""
from common import *
from sklearn.metrics import f1_score
a=np.load(R/'net.npz')
b=np.load(G/'DSP.npz')
assert np.array_equal(a['ids'],ids) and np.array_equal(b['ids'],ids)
z=np.column_stack([a['logits'][:,:5],b['logits'].mean(0)[:,5:]])
save('split_heads',z)
values=[]
with open(R/'split_heads.csv','w',newline='') as file:
    writer=csv.writer(file)
    writer.writerow(['fold','language','category','weighted'])
    for j in [0,1,2,3,4,'pooled']:
        ix=fold==j if j!='pooled' else np.ones(n,bool)
        l=f1_score(y[ix],z[ix,:5].argmax(1),average='macro')
        k=f1_score(c[ix],z[ix,5:].argmax(1),average='macro')
        values.append(.4*l+.6*k)
        writer.writerow([j,l,k,values[-1]])
log('mean SD pooled',np.mean(values[:5]),np.std(values[:5],ddof=1),values[-1])
