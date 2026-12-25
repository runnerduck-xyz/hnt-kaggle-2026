from common import *
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,confusion_matrix
from safetensors.numpy import save_file
import pandas as pd

def load(key):
    a=np.load((G if key=='DSP' else R)/(key+'.npz'))
    assert np.array_equal(ids,a['ids'])
    v=a['logits']
    if key=='DSP': v=v.mean(0)
    assert v.shape==(n,17) and np.isfinite(v).all()
    return v

def report(models):
    results=[]
    matrices=[]
    details=[]
    for name,z in models.items():
        l=z[:,:5].argmax(1)
        k=z[:,5:].argmax(1)
        for j in [0,1,2,3,4,'pooled']:
            mask=np.ones(n,bool) if j=='pooled' else fold==j
            a=f1_score(y[mask],l[mask],average='macro')
            b=f1_score(c[mask],k[mask],average='macro')
            per=f1_score(y[mask],l[mask],labels=np.arange(5),average=None,zero_division=0)
            results.append(dict(model=name,fold=j,language=a,category=b,score=.4*a+.6*b,
                          big3=per[[0,1,3]].mean(),es=per[2],zu=per[4]))
            cm=confusion_matrix(y[mask],l[mask],labels=np.arange(5))
            for lab,row in zip(lang,cm):
                matrices.append(dict(model=name,fold=j,truth=lab,**dict(zip(lang,row))))
        for truth,pred,labels in [(y,l,lang),(c,k,cats)]:
            for i,label in enumerate(labels):
                details.append(dict(model=name,label=label,support=sum(truth==i),predicted=sum(pred==i),
                    correct=sum((pred==i)&(truth==i)),f1=f1_score(truth==i,pred==i)))
    df=pd.DataFrame(results)
    df.to_csv(R/'scores.csv',index=False)
    pd.DataFrame(matrices).to_csv(R/'confusions.csv',index=False)
    pd.DataFrame(details).to_csv(R/'labels.csv',index=False)
    summary=df[df.fold!='pooled'].drop(columns='fold').groupby('model').agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary=summary.join(df[df.fold=='pooled'].set_index('model').drop(columns='fold').add_prefix('pooled_'))
    summary.to_csv(R/'summary.csv')
    log(summary.round(4).to_string())

def prior(p,tr):
    counts=np.bincount(12*y[tr]+c[tr],minlength=60).reshape(5,12)
    global_freq=(counts.sum(0)+1)/(counts.sum()+12)
    cond=(counts+10*global_freq)/(counts.sum(1,keepdims=True)+10)
    return np.log((p@cond).clip(min=1e-8)),cond

def fit_head(features,target,tr,va,tag,params):
    scale=StandardScaler().fit(features[tr])
    model=LogisticRegression(C=.1,max_iter=500).fit(scale.transform(features[tr]),target[tr])
    assert len(model.classes_)==len(np.unique(target))
    params[tag+'_scale']=scale.scale_
    params[tag+'_mean']=scale.mean_
    params[tag+'_coef']=model.coef_
    params[tag+'_bias']=model.intercept_
    return model.decision_function(scale.transform(features[va]))

def stack(models,clicks,stage):
    guard()
    net=models['net']
    result=np.full((n,17),np.nan)
    post=softmax(net[:,:5],axis=1)
    for f in range(5):
        params={}
        tr=fold!=f
        va=~tr
        if stage=='conditioned':
            result[va,:5]=net[va,:5]
            lp,params['prior']=prior(post,tr)
            # Keep each training fold out of its own empirical prior.
            for inner in range(5):
                if inner!=f:
                    mask=fold==inner
                    lp[mask]=prior(post[mask],tr&~mask)[0]
            x=np.column_stack([net[:,5:],post,lp])
        else:
            blocks=[models[k] for k in ['net','ivector','boau','DSP']]
            x=np.column_stack([*blocks,clicks] if stage=='fusion_click' else blocks)


            result[va,:5]=fit_head(x,y,tr,va,'lang',params)
        result[va,5:]=fit_head(x,c,tr,va,'cat',params)
        log(stage,f,'stored scalars',sum(t.size for t in params.values()))
        save_file({k:np.ascontiguousarray(v) for k,v in params.items()},str(R/f'{stage}{f}.safetensors'))
    save(stage,result)
    return result

if __name__=='__main__':
    models={k:load(k) for k in ['net','ivector','boau','DSP']}
    clicks=pd.read_csv(R/'clicks.csv')
    assert np.array_equal(clicks.Id,ids)
    for key in ['conditioned','fusion','fusion_click']:
        models[key]=stack(models,np.log1p(clicks.rate.to_numpy()),key)
    report(models)

