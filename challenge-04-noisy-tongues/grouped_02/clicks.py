"""Step 4. Predefined impulse statistic; no source or test lookup."""
from common import *
import soundfile as sf
from scipy.fft import rfft,irfft
from scipy.signal import find_peaks
from concurrent.futures import ThreadPoolExecutor

def detector(x):
    # Identify voiced context using periodicity over 40 ms windows at 10 ms hops.
    x=x/(np.std(x)+1e-9)
    windows=np.lib.stride_tricks.sliding_window_view(x,640)[::160].copy()
    windows-=windows.mean(1,keepdims=True)
    energy=np.mean(windows**2,axis=1)
    ac=irfft(np.abs(rfft(windows,n=1280))**2)[:,:230]
    periodic=ac[:,46:].max(1)>.33*ac[:,0]
    voiced=periodic & (energy>np.percentile(energy,90)*.01)
    # Search 10 ms blocks, one strongest peak per block. Require periodic
    # speech in a neighboring frame since an impulse can disrupt autocorrelation.
    blocks=np.abs(x[:len(voiced)*160].reshape(-1,160))
    pos=blocks.argmax(1)+np.arange(len(blocks))*160
    ix=np.arange(len(blocks))
    context=np.convolve(voiced.astype(int),np.ones(7),mode='same')>=2
    mask=context & (pos>=320) & (pos<len(x)-320) & (np.abs(x[pos])>5*np.sqrt(energy+1e-8))
    pos=pos[mask]
    if not len(pos): return 0.,0,voiced.sum()*.01
    around=x[pos[:,None]+np.arange(-320,320)]
    burst=around[:,281:360]  # 79 samples < 5 ms at 16 kHz
    outside=np.column_stack([around[:,:281],around[:,360:]])
    isolated=(burst**2).mean(1)>4*(outside**2).mean(1)
    p=abs(rfft(burst*np.hanning(79),n=128)[:,1:])**2+1e-12
    flatness=np.exp(np.log(p).mean(1))/p.mean(1)
    hit=pos[isolated & (flatness>.25) & (p[:,24:].sum(1)>.15*p.sum(1))]
    count=int((np.diff(np.r_[-500,hit])>160).sum())
    seconds=voiced.sum()*.01
    return count/max(seconds,.1),count,seconds

def read_one(path):
    x,sr=sf.read(path,dtype='float32')
    assert sr==16000
    return detector(x)

if __name__=='__main__':
    guard()
    with ThreadPoolExecutor(4) as pool:
        results=[]
        for i,row in enumerate(pool.map(read_one,paths)):
            results.append(row)
            if i%500==0: log(i)
    with (R/'clicks.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['Id','rate','count','voiced_seconds'])
        writer.writerows((key,*v) for key,v in zip(ids,results))
    rates=np.array(results)[:,0]
    for key in [*lang,'other']:
        mask=lang[y]==key if key!='other' else lang[y]!='zu'
        log(key,mask.sum(),'mean',rates[mask].mean(),'quartiles',np.percentile(rates[mask],[25,50,75]))
    log('zu',list(zip(ids[lang[y]=='zu'].tolist(),rates[lang[y]=='zu'].tolist())))
