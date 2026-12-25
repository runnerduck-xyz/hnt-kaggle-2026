"""CPU-only class calibration screen. Only S4/S6 standard seed-0 training partitions."""
import sys
from pathlib import Path
import numpy as np
import torch
import pandas as pd
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT/'bundle'))
import common as C
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
rows=[]
def screen(name, path):
    with np.load(path) as d:
        feat, lg, y0, yt = [torch.from_numpy(d[k]) for k in ('f_fit','l_fit','y_fit','y_eval')]
        f = torch.cat((feat,torch.from_numpy(d['f_eval'])))
        l = torch.cat((lg,torch.from_numpy(d['l_eval'])))
    cls, y, cnt = torch.unique(y0,return_inverse=True,return_counts=True)
    C.N_CLS=n=len(cls)
    sy=np.searchsorted(cls.numpy(),yt.numpy())
    assert np.all(np.append(cls.numpy(),14)[sy]==yt.numpy())
    fit=len(y)
    st=C.fit_stats(feat,y)
    raw=C.raw_scores(f,l,st)
    ps=l.argmax(1)
    levels=torch.linspace(0,1,201)
    parts=['rel_maha','entropy']
    ref={p:torch.quantile(raw[p][:fit],levels) for p in parts}
    base=C.method_score(f,l,st,'+'.join(parts),ref)
    logc=cnt.float().log()-cnt.float().log().mean()
    labelprior=logc[ps]
    nm=path.stem.split('_std_s0_')[-1]
    cond={}
    for kind,idx in [('pred',ps[:fit]),('true',y)]:
        classrank=torch.zeros_like(base)
        for p in parts:
            for i in range(n):
                sel=ps==i
                cr=torch.quantile(raw[p][:fit][idx==i],levels)
                classrank[sel]+=0.5*torch.searchsorted(cr,raw[p][sel]).float()/201
        cond[kind]=classrank
    valid=sy<n
    bal=np.ones(len(sy))
    bal[valid]=valid.sum()/n/np.bincount(sy)[sy[valid]]
    rare=np.append(cnt.numpy()<100,False)[sy]
    def measure(which,a,s=base,pred=ps):
        thr=torch.quantile(s[:fit],.92)
        reject=s[fit:]>thr
        out=torch.where(reject,n,pred[fit:]).numpy()
        def fs(w):
            mat=np.bincount(sy*(n+1)+out,weights=w,minlength=(n+1)**2).reshape((n+1,n+1))
            score=2*np.diag(mat)/(mat.sum(0)+mat.sum(1))
            return score[:-1].mean(),score[-1]
        k,u=fs(None)
        kb,ub=fs(bal)
        rows.append(dict(arm=name,pair=nm,kind=which,a=a,score=k*u,k=k,u=u,equal=kb*ub,
                   known=(pred[fit:].numpy()[valid]==sy[valid]).mean(),rare_rej=reject.numpy()[rare].mean(),
                   unk_recall=reject.numpy()[~valid].mean()))
    measure('base',0)
    for a in [-1,-.5,-.25,-.1,.1,.25,.5,1]:
        new=l+a*logc
        measure('logprior',a,pred=new.argmax(1))
        for k,cl in cond.items():
            measure('rank_'+k,a,base+a*(cl-base))
    for a in [-.06,-.04,-.02,-.01,-.005,.005,.01,.02,.04,.06]:
        measure('prior_rank',a,base+a*labelprior)
    for a in [-1,-.5,-.25,.25,.5,1]:
        # Scale the distance to maximum novelty by class frequency.
        measure('prior_tail',a,1-(1-base)*torch.exp(a*labelprior))
for name,pattern in [('S6','cx_s6_ce_192_e80_std_s0_*.npz'),('S4','s4_oe_std_s0_*.npz')]:
    paths=sorted((ROOT/'results').glob(pattern))
    assert len(paths)==7
    for fp in paths:
        screen(name,fp)
    print(name,'done',flush=True)
t=pd.DataFrame(rows)
g=t[t.kind=='base'].set_index(['arm','pair'])
for c in ['score','equal']:
    t[c+'_d']=t[c]-g[c].reindex(pd.MultiIndex.from_frame(t[['arm','pair']])).values
t['wins']=t.score_d>0
t.to_csv(OUT/'class.csv',index=False)
summ=t.groupby(['kind','a','arm']).agg(d=('score_d','mean'),db=('equal_d','mean'),w=('wins','sum'),worst=('score_d','min')).unstack()
print(summ.round(4).to_string())
print(t[t.kind=='base'].groupby('arm').mean(numeric_only=True))
