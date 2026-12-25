from prepare import R,np,pd
from compare import LANG,CATS,N,score
from sklearn.metrics import f1_score

def metric(y,p,k):
    cm=np.bincount(y*k+p,minlength=k*k).reshape(k,k)
    den=cm.sum(0)+cm.sum(1)
    return (2*cm.diagonal()[den>0]/den[den>0]).mean()

def tune(x,y):
    k=x.shape[1]
    bias=np.zeros(k)
    support=np.bincount(y,minlength=k)
    for step in (1,.5,.25):
        for j in range(k):
            best=metric(y,(x+bias).argmax(1),k)
            chosen=bias[j]
            for change in [-step,step]:
                candidate=bias.copy()
                candidate[j]+=change
                p=(x+candidate).argmax(1)
                if change>0 and (p==j).sum()>2*support[j]: continue
                value=metric(y,p,k)
                if value>best+1e-7:
                    chosen,best=candidate[j],value
            bias[j]=chosen
    return bias

d=pd.read_csv(R/'folds.csv')
assert d.Id.is_unique and len(d)==3113 and d.groupby('group').fold.nunique().max()==1
y=np.array([[LANG.index(a),CATS.index(b)] for a,b in zip(d.language,d.categories)])
folds=d.fold.to_numpy()
rows,labels,summary=[],[],[]
for name in ['N1','N2','N3','CMN','DSP','CNN']:
    file=R/(name+'.npz')
    if not file.exists(): continue
    a=np.load(file)
    assert np.array_equal(a['ids'],d.Id)
    x=a['logits'].mean(0)
    assert x.shape==(len(d),17) and np.isfinite(x).all()
    biases=np.zeros((5,17))
    for i in range(5):
        tr=folds!=i
        for j,s in enumerate([slice(None,N),slice(N,None)]):
            biases[i,s]=tune(x[tr,s],y[tr,j])
    np.save(R/(name+'_bias.npy'),biases)
    for setting,z in [('raw',x),('adjusted',x+biases[folds])]:
        pred=np.column_stack([z[:,:N].argmax(1),z[:,N:].argmax(1)])
        info=dict(model=name,setting=setting)
        scores=[]
        for i in range(5):
            val=folds==i
            result=score(y[val],pred[val])
            rows.append(dict(**info,fold=i,**result))
            scores.append(result)
        pooled=score(y,pred)
        summary.append(dict(**info,**{k+'_'+stat:fn([r[k] for r in scores]) for k in pooled
                     for stat,fn in [('mean',np.mean),('sd',lambda v:np.std(v,ddof=1))]},
                     pooled=pooled['weighted']))
        for j,names in enumerate([LANG,CATS]):
            for idx,label in enumerate(names):
                true=y[:,j]==idx
                labels.append(dict(**info,label=label,support=true.sum(),groups=d.group[true].nunique(),
                    folds=d.fold[true].nunique(),predicted=(pred[:,j]==idx).sum(),
                    f1=f1_score(true,pred[:,j]==idx)))
for dest,table in [('scores',rows),('labels',labels),('summary',summary)]:
    pd.DataFrame(table).to_csv(R/(dest+'.csv'),index=False)
print(pd.DataFrame(summary).round(4).to_string(index=False))
