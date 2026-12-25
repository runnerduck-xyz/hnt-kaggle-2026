from common import *
from scipy.special import softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from safetensors.numpy import save_file

def cluster(x,k):
    km=MiniBatchKMeans(k,random_state=42,batch_size=2048,init='random',n_init=1,max_iter=12,max_no_improvement=None)
    km.fit(x)
    log('kmeans',k,km.n_iter_)
    return km.cluster_centers_

def post(x,m,var,w):
    coef=1/var
    a=(np.log(var)+m*m*coef).sum(1)-2*np.log(w)
    return softmax(x@(m*coef).T-.5*((x*x)@coef.T+a),axis=1)

def ubm(x):
    m=cluster(x,256)
    v=np.ones_like(m)
    w=np.ones(256,'f')/256
    for _ in range(7):
        count=np.zeros(256,'f')
        s=np.zeros_like(m)
        q=np.zeros_like(m)
        for a in np.array_split(x,16):
            p=post(a,m,v,w)
            count+=p.sum(0)
            s+=p.T@a
            q+=p.T@(a*a)
        w=(count+.01)/(len(x)+2.56)
        m=s/count[:,None].clip(min=.001)
        v=(q/count[:,None].clip(min=.001)-m*m).clip(min=.03)
    return m,v,w

def posterior(T,N,F):
    k=T.shape[-1]
    gram=(T.transpose(0,2,1)@T).reshape(len(T),-1)
    cov=np.linalg.inv((N@gram).reshape(-1,k,k)+np.eye(k,dtype='f'))
    r=F.reshape(len(N),-1)@T.reshape(-1,k)
    return (cov@r[:,:,None]).squeeze(-1),cov

def train_tv(N,F):
    k=24
    T=np.random.default_rng(42).normal(0,.05,(F.shape[1],F.shape[2],k)).astype('f')
    for _ in range(6):
        mu,cov=posterior(T,N,F)
        moment=cov+mu[:,:,None]*mu[:,None,:]
        lhs=(N.T@moment.reshape(len(N),-1)).reshape(-1,k,k)
        rhs=(F.reshape(len(N),-1).T@mu).reshape(T.shape)
        T=rhs@np.linalg.inv(lhs+.01*np.eye(k,dtype='f'))
    return T

def classifier(x,tr,va,params,prefix):
    heads=[]
    for tag,target in [('l',y),('c',c)]:
        fit=LogisticRegression(C=3,max_iter=250,class_weight='balanced').fit(x[tr],target[tr])
        assert np.array_equal(fit.classes_,np.unique(target))
        heads.append(fit.decision_function(x[va]))
        params[prefix+tag+'coef']=fit.coef_
        params[prefix+tag+'bias']=fit.intercept_
    return np.column_stack(heads)

def store(params,f):
    log('fold',f,'stored scalar counts',{k:v.size for k,v in params.items()},'total',sum(v.size for v in params.values()))
    save_file({k:np.ascontiguousarray(v) for k,v in params.items()},str(R/f'classical{f}.safetensors'))
