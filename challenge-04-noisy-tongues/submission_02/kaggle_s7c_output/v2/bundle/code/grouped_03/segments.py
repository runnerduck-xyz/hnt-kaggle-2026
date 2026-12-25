from common import *
D=R.parent/'grouped_02'
lens=np.load(D/'lengths.npy')
mel=np.memmap(D/'mel.bin',dtype='uint8',mode='r').reshape(-1,80)
assert lens.sum()==len(mel)
def describe(m):
    # 128 overlapping segments. Aggregate band means over each segment.
    starts=np.rint(np.linspace(0,len(m)-200,128)).astype(int)
    cs=np.vstack([np.zeros((1,80),'f'),m.cumsum(axis=0,dtype='f')])
    z=(cs[starts+200]-cs[starts])/1400-18.5
    return np.vstack([z.mean(0),z.std(0),np.ptp(z,axis=0),np.percentile(z,[10,50,90],axis=0)]).ravel()
a=np.stack([describe(x) for x in np.split(mel,np.cumsum(lens)[:-1])])
dsp=np.load(G/'inputs.npz')
base=np.load(R.parent/'comparison/train_features.npz')
ix={i:j for j,i in enumerate(base['ids'])}
assert np.array_equal(dsp['ids'],ids)
# Omit the transient feature (column 4) per grouped_02 review.
blocks=np.delete(dsp['blocks'],4,axis=1)
features=np.column_stack([base['X'][[ix[i] for i in ids],1,48:],blocks,a]).astype('f')
assert np.isfinite(features).all()
np.savez(R/'features.npz',ids=ids,x=features)
log(features.shape)
