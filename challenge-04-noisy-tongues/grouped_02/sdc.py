from common import *
from scipy.fft import dct
length=np.load(R/'lengths.npy')
x=np.memmap(R/'mel.bin',mode='r',dtype='uint8').reshape(-1,80)
out=np.lib.format.open_memmap(R/'sdc.npy',mode='w+',shape=(n,384,56),dtype='float32')
for i,a in enumerate(np.split(x,np.cumsum(length)[:-1])):
    m=a.astype('f')/7-18.5
    e=np.log(np.exp(m).mean(1)+1e-9)
    voiced=np.flatnonzero(e>np.percentile(e,90)-3.5)
    # Preserve successive frames in twelve short spans across active regions.
    centers=voiced[np.linspace(0,len(voiced)-1,12).astype(int)]
    frames=(centers[:,None]+np.arange(-16,16)).clip(0,len(m)-1).ravel()
    cep=dct(m-m.mean(0),axis=1,norm='ortho')[:,:7]
    points=frames[:,None]+np.arange(7)*3
    delta=cep[(points+1).clip(max=len(m)-1)]-cep[(points-1).clip(0,len(m)-1)]
    out[i]=np.column_stack([cep[frames],delta.reshape(384,49)])
out.flush()
log('SDC ready')

