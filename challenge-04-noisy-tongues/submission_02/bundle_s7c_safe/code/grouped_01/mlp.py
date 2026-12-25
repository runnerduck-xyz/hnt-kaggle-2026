from prepare import R,np,pd
from compare import fit,LANG,CATS,N,torch

def run(name,values,d):
    d2=pd.read_csv(R/'folds.csv')
    assert d.equals(d2)
    y=torch.tensor([[LANG.index(a),CATS.index(b)] for a,b in zip(d.language,d.categories)])
    x=torch.tensor(values,dtype=torch.float32)
    outputs=np.full((3,len(d),N+len(CATS)),np.nan,dtype='f')
    for fold in range(5):
        tr,va=np.where(d.fold!=fold)[0],np.where(d.fold==fold)[0]
        z=((x-x[tr].mean(0))/x[tr].std(0).clamp(min=1e-6)).clamp(-6,6)
        for j,seed in enumerate([42,43,44]):
            net=fit(z[tr],y[tr],seed)
            with torch.no_grad():
                outputs[j,va]=net(z[va]).numpy()
        print(name,fold)
    assert np.isfinite(outputs).all()
    np.savez(R/(name+'.npz'),ids=d.Id.to_numpy(str),logits=outputs,seeds=[42,43,44])
    return outputs

if __name__=='__main__':
    d=pd.read_csv(R/'folds.csv')
    a=np.load(R/'inputs.npz')
    assert np.array_equal(d.Id,a['ids'])
    old=np.load(R.parent/'comparison/train_features.npz')
    ix=pd.Index(old['ids']).get_indexer(d.Id)
    assert min(ix)>=0
    raw,clean=old['X'][ix].transpose(1,0,2)
    n1=run('N1',raw,d)
    n2=run('N2',clean,d)
    np.savez(R/'N3.npz',ids=a['ids'],logits=np.concatenate([n2[:,:,:N],n1[:,:,N:]],2),seeds=[42,43,44])
    # All statistics except the first 48 are already invariant to constant
    # band shifts (DCT is linear, covariance and differences are centered).
    cmn=clean[:,48:]
    run('CMN',cmn,d)
    run('DSP',np.column_stack([cmn,a['blocks']]),d)
