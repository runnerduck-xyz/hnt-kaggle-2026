from common import *
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize
from safetensors.numpy import save_file,load_file

def combine(x,target,tr):
    # x rows by class by model. Use normalized positive weights separately per class.
    a=x[tr].astype(float)
    truth=np.eye(a.shape[1])[target[tr]]
    def fun(theta):
        w=softmax(theta.reshape(a.shape[1:]),axis=1)
        logits=(a*w).sum(2)
        lp=log_softmax(logits,axis=1)
        grad=((np.exp(lp)-truth)[:,:,None]*a).mean(0)
        penalty=.001
        g=w*(grad-(w*grad).sum(1,keepdims=True))
        return -(lp*truth).sum()/len(a)+penalty*(theta@theta)/2,g.ravel()+penalty*theta
    res=minimize(fun,np.zeros(a.shape[1]*a.shape[2]),jac=True,method='L-BFGS-B')
    if not res.success: raise RuntimeError(res.message)
    return softmax(res.x.reshape(a.shape[1:]),axis=1)

def score(y,p,k):
    cm=np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    d=cm.sum(0)+cm.sum(1)
    return (2*cm.diagonal()[d>0]/d[d>0]).mean()

def rare_bias(z,t,rare):
    bias=np.zeros(z.shape[1])
    counts=np.bincount(t,minlength=len(bias))
    for step in [1,.5,.25]:
        for j in rare:
            best=score(t,(z+bias).argmax(1),len(bias))
            value=bias[j]
            for delta in [-step,step]:
                b=bias.copy()
                b[j]+=delta
                p=(z+b).argmax(1)
                if delta>0 and (p==j).sum()>counts[j]*2: continue
                metric=score(t,p,len(bias))
                if metric>best+1e-8: best,value=metric,b[j]
            bias[j]=value
    return bias

def crossfit(x,target,name,folder):
    guard()
    raw=np.full(x.shape[:2],np.nan)
    tuned=raw.copy()
    for f in range(5):
        tr=fold!=f
        weights=combine(x,target,tr)
        raw[~tr]=(x[~tr]*weights).sum(2)
        inner=np.full_like(raw,np.nan)
        params={'weights':weights}
        for j in range(5):
            if f==j: continue
            inner_w=combine(x,target,tr&(fold!=j))
            params['inner_'+str(j)]=inner_w
            inner[fold==j]=(x[fold==j]*inner_w).sum(2)
        assert np.isfinite(inner[tr]).all()
        rare=[2,4] if name=='language' else np.where(np.bincount(target[tr],minlength=12)<40)[0]
        bias=rare_bias(inner[tr],target[tr],rare)
        params['bias']=bias
        path=folder/f'{name}_{f}.safetensors'
        save_file(params,str(path))
        fitted=load_file(str(path))
        np.testing.assert_allclose(fitted['weights'].sum(1),1)
        tuned[~tr]=raw[~tr]+bias
    assert np.isfinite(tuned).all()
    return raw,tuned
