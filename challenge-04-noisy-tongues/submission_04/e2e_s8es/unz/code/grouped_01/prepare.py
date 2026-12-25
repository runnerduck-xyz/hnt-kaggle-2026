import sys
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'comparison'))
from features import DATA, np, pd, sf, window, bank, rfft, resample_poly, ThreadPoolExecutor
from scipy.fft import irfft
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

def dsp(x,p):
    # Envelope-based rhythm proxies and short broadband transients.
    e=np.log(p.sum(1)+1e-8)
    smooth=gaussian_filter1d(e,2)
    voiced=smooth>np.percentile(smooth,90)-3
    peaks=find_peaks(smooth,distance=6,prominence=.6)[0]
    cuts=np.r_[0,np.where(np.diff(voiced))[0]+1,len(e)]
    durations=np.diff(cuts)*.02
    v=durations[voiced[cuts[:-1]]]
    c=durations[~voiced[cuts[:-1]]]
    diff=np.abs(np.diff(v))
    flux=np.maximum(np.diff(np.log(p+1e-8),axis=0),0).mean(1)
    # 40 ms autocorrelation every 100 ms, 70–350 Hz.
    frames=np.lib.stride_tricks.sliding_window_view(x,640)[::1600].copy()
    frames-=frames.mean(1,keepdims=True)
    ac=irfft(abs(rfft(frames,n=1280))**2)[:,:230]
    ac/=np.maximum(ac[:,:1],1e-8)
    lag=ac[:,46:].argmax(1)+46
    good=ac.max(1)>.1
    good &= ac[:,46:].max(1)>.35
    pitch=16000/lag[good]
    return [voiced.mean(),len(peaks)*50/len(e),np.std(c) if len(c) else 0,
            200*np.mean(diff/(v[1:]+v[:-1])) if len(diff) else 0,
            np.mean((flux>2)&voiced[1:]),np.percentile(flux,99),good.mean(),
            *(np.percentile(pitch,[10,50,90]) if len(pitch) else [0]*3)]

def extract(row):
    x,sr=sf.read(DATA/row.audio_path,dtype='float32',always_2d=True)
    x=x.mean(1)
    if abs(x).max()<1e-10: return None
    if sr!=16000: x=resample_poly(x,16000,sr)
    x/=max(x.std(),1e-6)
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::320]
    p=(abs(rfft(frames*window,n=512))**2)@bank.T
    floor=np.partition(p,len(p)//5,axis=0)[len(p)//5]
    log=np.log(p+1e-8)
    fp=np.r_[log.mean(0),np.log(floor+1e-8)]
    fp-=fp.mean()
    clean=np.maximum(p-1.5*floor,.1*p)
    np.save(R/'mel'/row.Id,np.log(clean+1e-8).astype('float16'))
    return fp/np.linalg.norm(fp),dsp(x,clean)

if __name__=='__main__':
    (R/'mel').mkdir(exist_ok=True)
    df=pd.read_csv(DATA/'train.csv')
    ids,fp,blocks=[],[],[]
    with ThreadPoolExecutor(6) as pool:
        for i,result in enumerate(pool.map(extract,df.itertuples())):
            if result is None:
                print('silent',df.Id[i])
                continue
            ids.append(df.Id[i])
            fp.append(result[0])
            blocks.append(result[1])
            if i%250==0: print(i)
    assert set(df.Id)-set(ids)=={'train_1443','train_2005','train_2088'}
    assert np.isfinite(fp).all() and np.isfinite(blocks).all()
    np.savez(R/'inputs.npz',ids=ids,fp=fp,blocks=blocks)
    print('ready',len(ids))
