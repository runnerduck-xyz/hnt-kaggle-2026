from stack import *
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix

def get_oof(arm,seed):
    result=np.full((n,5 if arm=='cnn' else 17),np.nan)
    for f in range(5):
        key=f'{arm}_{f}_{seed}'
        va=fold==f
        with np.load(R/(key+'.npz')) as a:
            assert np.array_equal(a['ids'],ids)
            result[va,:5]=a['language'][va]
        if arm!='cnn':
            with np.load(R/('clip_'+key+'.npz')) as a:
                assert np.array_equal(a['ids'],ids[va])
                result[va,5:]=a['category']
    assert np.isfinite(result).all()
    return result

def collect(extended=False):
    models={}
    arms=['logmel','pcen']+(['cnn'] if extended else [])
    with np.load(G/'DSP.npz') as a:
        assert np.array_equal(a['ids'],ids)
        dsp=a['logits'].mean(0)[:,5:]
    pooled=[]
    for arm in arms:
        pair=[]
        for seed in (42,43):
            pred=get_oof(arm,seed)
            pair.append(pred)
            models[arm+str(seed)+'_dsp']=np.column_stack([pred[:,:5],dsp])
            if arm!='cnn': models[arm+str(seed)+'_clip']=pred
        avg=np.mean(pair,axis=0)
        pooled.append(avg)
        models[arm+'_dsp']=np.column_stack([avg[:,:5],dsp])
        if arm!='cnn': models[arm+'_clip']=avg
    return models,np.stack([block[:,:5] for block in pooled],2),np.stack([block[:,5:] for block in pooled[:2]]+[dsp],2)

def summarize(folder,models):
    rows_out,matrices,labels=[],[],[]
    for name,z in models.items():
        assert np.isfinite(z).all() and z.shape==(n,17)
        np.savez(folder/(name+'.npz'),ids=ids,fold=fold,logits=z)
        lp=z[:,:5].argmax(1)
        cp=z[:,5:].argmax(1)
        for f in [0,1,2,3,4,'pooled']:
            ix=fold==f if f!='pooled' else np.ones(n,bool)
            l=f1_score(y[ix],lp[ix],average='macro')
            k=f1_score(c[ix],cp[ix],average='macro')
            per=f1_score(y[ix],lp[ix],average=None,labels=np.arange(5),zero_division=0)
            rows_out.append(dict(model=name,fold=f,weighted=.4*l+.6*k,language=l,category=k,
                                 big3=per[[0,1,3]].mean(),es=per[2],zu=per[4]))
            cm=confusion_matrix(y[ix],lp[ix],labels=np.arange(5))
            assert np.isclose(l,score(y[ix],lp[ix],5)) and np.isclose(k,score(c[ix],cp[ix],12))
            for label,row in zip(lang,cm):
                matrices.append(dict(model=name,fold=f,truth=label,**dict(zip(lang,row))))
        for truth,pred,names in [(y,lp,lang),(c,cp,cats)]:
            for j,label in enumerate(names):
                labels.append(dict(model=name,label=label,support=sum(truth==j),predicted=sum(pred==j),
                             correct=sum((truth==j)&(pred==j)),f1=f1_score(truth==j,pred==j)))
    df=pd.DataFrame(rows_out)
    df.to_csv(folder/'scores.csv',index=False)
    stats=df[df.fold!='pooled'].drop(columns='fold').groupby('model').agg(['mean','std'])
    stats.columns=['_'.join(pair) for pair in stats.columns]
    summary=df[df.fold=='pooled'].drop(columns='fold').set_index('model').add_prefix('pooled_').join(stats)
    summary.to_csv(folder/'summary.csv')
    pd.DataFrame(labels).to_csv(folder/'labels.csv',index=False)
    pd.DataFrame(matrices).to_csv(folder/'confusions.csv',index=False)
    r=summary.loc['stack']
    text=['# Grouped 03 validation','',f"Primary pooled weighted F1 **{r.pooled_weighted:.4f}**. Fold mean {r.weighted_mean:.4f} ± {r.weighted_std:.4f}.",
          '', 'The stack combines network language and clip-level category predictions. Bias calibration is a separate diagnostic. The underlying out-of-fold models are shared across calibration fits. This is not a fully nested retraining of the networks. Proxy groups and extremely rare classes limit generalization claims.','',
          '| Model | Pooled weighted | Language | Category | Big 3 | es | zu | Fold mean ± SD |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,v in summary.iterrows():
        text.append(f'| {key} | {v.pooled_weighted:.4f} | {v.pooled_language:.4f} | {v.pooled_category:.4f} | {v.pooled_big3:.4f} | {v.pooled_es:.4f} | {v.pooled_zu:.4f} | {v.weighted_mean:.4f} ± {v.weighted_std:.4f} |')
    for key in ['stack','stack_bias','fusion_A','fusion_B']:
        text+=['','## '+key,'','True language by predicted language','','| True | ar | en | es | fr | zu |','|---|---:|---:|---:|---:|---:|']
        for m in matrices:
            if m['model']==key and m['fold']=='pooled':
                text.append('| '+' | '.join(str(m[j]) for j in ['truth',*lang])+' |')
        text+=['','| Label | Support | Predictions | F1 |','|---|---:|---:|---:|']
        for item in labels:
            if item['model']==key:
                text.append("| {label} | {support} | {predicted} | {f1:.4f} |".format(**item))
    (folder/'report.md').write_text('\n'.join(text),encoding='utf8')
    log('verified metrics',len(models),'primary pooled',r.pooled_weighted)
    return summary

def add_fusions(models,logmel,pcen,stacked):
    # Freeze this pair even when a third language network is available.
    language=(logmel[:,:5]+pcen[:,:5])/2
    models['fusion_A']=np.column_stack([language,logmel[:,5:]])
    models['fusion_B']=np.column_stack([language,stacked[:,5:]])

def evaluate(folder,models,L,C):
    folder.mkdir(exist_ok=True)
    l,lb=crossfit(L,y,'language',folder)
    k,kb=crossfit(C,c,'category',folder)
    models.update(equal_clip=np.column_stack([L.mean(2),C[:,:,:2].mean(2)]),
                  stack_dsp=np.column_stack([l,C[:,:,2]]),stack_clip=np.column_stack([l,C[:,:,:2].mean(2)]),
                  stack=np.column_stack([l,k]),stack_bias=np.column_stack([lb,kb]))
    add_fusions(models,np.column_stack([L[:,:,0],C[:,:,0]]),
                np.column_stack([L[:,:,1],C[:,:,1]]),models['stack'])
    return summarize(folder,models)
if __name__=='__main__':
    extended='--cnn' in sys.argv
    evaluate(R/('extended' if extended else 'required'),*collect(extended))
