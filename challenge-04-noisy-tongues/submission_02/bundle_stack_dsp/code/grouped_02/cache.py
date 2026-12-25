from common import *
import soundfile as sf
from scipy.fft import rfft
from concurrent.futures import ThreadPoolExecutor
edges=np.geomspace(740,8600,82)-700
f=np.fft.rfftfreq(512,1/16000)
a,b,h=[v[:,None] for v in [edges[:-2],edges[1:-1],edges[2:]]]
mel=np.maximum(0,np.minimum((f-a)/(b-a),(h-f)/(h-b))).astype('f')
win=np.hanning(400).astype('f')
def extract(i):
    x,sr=sf.read(paths[i],dtype='float32')
    assert sr==16000 and x.ndim==1
    x/=max(x.std(),1e-6)
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::320]
    p=(abs(rfft(frames*win,n=512))**2)@mel.T
    z=np.log(1e-8+p)
    return np.rint(np.clip((z+18.5)*7,0,255)).astype('uint8')
with ThreadPoolExecutor(4) as pool,open(R/'mel.bin','wb') as file:
    lengths=[]
    for i,z in enumerate(pool.map(extract,range(n))):
        z.tofile(file)
        lengths.append(len(z))
        if i%250==0: log(i)
np.save(R/'lengths.npy',lengths)
log('ready',sum(lengths))
