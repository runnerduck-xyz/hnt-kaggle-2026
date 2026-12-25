from ivector import *
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from scipy.sparse import csr_matrix
sdc=np.load(R/'sdc.npy',mmap_mode='r')
iv=np.full((n,17),np.nan)
bo=iv.copy()
for f in range(5):
    guard()
    tr=np.where(fold!=f)[0]
    va=np.where(fold==f)[0]
    log('fold',f)
    sample=sdc[tr,::24,:].reshape(-1,56)
    pca=PCA(n_components=16,whiten=True,svd_solver='full').fit(sample)
    x=pca.transform(sample).astype('f')
    m,v,w=ubm(x)
    centers=cluster(x,512)
    params=dict(mean=pca.mean_,components=pca.components_,variance=pca.explained_variance_,
                gmm=m,variances=v,prior=w,centers=centers)
    N=np.empty((n,256),'f')
    F=np.empty((n,256,16),'f')
    codes=np.empty((n,384),np.int32)
    for begin in range(0,n,16):
        sl=slice(begin,begin+16)
        a=pca.transform(sdc[sl].reshape(-1,56)).astype('f')
        resp=post(a,m,v,w).reshape(-1,384,256)
        N[sl]=resp.sum(1)
        F[sl]=(resp.transpose(0,2,1)@a.reshape(-1,384,16)-N[sl,:,None]*m)/np.sqrt(v)
        codes[sl]=(a@centers.T-.5*(centers**2).sum(1)).argmax(1).reshape(-1,384)
    log('stats ready')
    T=train_tv(N[tr],F[tr])
    params['tv']=T
    vectors=posterior(T,N,F)[0]
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True).clip(min=1e-7)
    lda=LinearDiscriminantAnalysis().fit(vectors[tr],y[tr])
    params['lda_mean']=lda.xbar_
    params['lda_projection']=lda.scalings_[:,:4]
    iv[va]=classifier(np.column_stack([vectors,lda.transform(vectors)]),tr,va,params,'iv')
    del F,N
    spans=codes.reshape(n,12,32)
    bigrams=512+spans[:,:,:-1]*512+spans[:,:,1:]
    col=np.column_stack([codes,bigrams.reshape(n,-1)])
    counts=csr_matrix((np.ones(col.size,'f'),col.ravel(),np.arange(n+1)*col.shape[1]),shape=(n,512+512**2))
    counts.sum_duplicates()
    tf=TfidfTransformer(sublinear_tf=True).fit(counts[tr])
    params['idf']=tf.idf_
    features=tf.transform(counts)
    for key,target,part in [('bl',y,slice(0,5)),('bc',c,slice(5,None))]:
        fit=SGDClassifier(loss='log_loss',alpha=1e-5,max_iter=35,tol=None,random_state=42,average=True).fit(features[tr],target[tr])
        bo[va,part]=fit.decision_function(features[va])
        params[key+'weight']=fit.coef_
        params[key+'bias']=fit.intercept_
    store(params,f)
    del params,fit
save('ivector',iv)
save('boau',bo)
