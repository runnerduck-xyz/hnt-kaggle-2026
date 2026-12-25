"""Exercise the scoring and fitting paths with dummy logits. Never persist dummy scores."""
from evaluate import *
import tempfile
from category import fit,features
rng=np.random.default_rng(7)
with tempfile.TemporaryDirectory(dir=R) as tmp:
    for m in [2,3]:
        X=rng.normal(size=(n,5,m))
        K=rng.normal(size=(n,12,3))
        summary=evaluate(Path(tmp),{},X,K)
        assert len(summary)==7
        for key in ('fusion_A','fusion_B'):
            with np.load(Path(tmp)/(key+'.npz')) as result, np.load(Path(tmp)/'stack.npz') as base:
                np.testing.assert_array_equal(result['logits'][:,:5],(X[:,:,0]+X[:,:,1])/2)
                np.testing.assert_array_equal(result['logits'][:,5:],K[:,:,0] if key=='fusion_A' else base['logits'][:,5:])
        for head,source in [('language',X),('category',K)]:
            for f in range(5):
                obj=load_file(str(Path(tmp)/f'{head}_{f}.safetensors'))
                assert np.all(obj['weights']>=0)
                if head=='language': assert np.all(obj['bias'][[0,1,3]]==0)
                else: assert np.all(obj['bias'][np.bincount(c[fold!=f])>=40]==0)
                sl=slice(0,5) if head=='language' else slice(5,None)
                with np.load(Path(tmp)/'stack.npz') as result:
                    np.testing.assert_allclose(result['logits'][fold==f,sl],(source[fold==f]*obj['weights']).sum(2))
x=features(dict(ids=ids,count=np.full(n,10),embedding=rng.normal(size=(n,768)),language=X[:,:,0]))
a,_=fit(x,0,42,steps=10)
x[fold==0]+=1000
b,_=fit(x,0,42,steps=10)
assert not np.array_equal(a,b)
log('Synthetic tests passed')
