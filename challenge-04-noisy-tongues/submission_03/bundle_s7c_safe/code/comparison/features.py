"""Extract matched clean-up and baseline descriptors from the same audio."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from scipy.fft import rfft, dct
from scipy.signal import resample_poly
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent/'data'
freq = np.fft.rfftfreq(512,1/16000)
edges = np.geomspace(750,8500,50)-700
left, mid, right = (v[:,None] for v in (edges[:-2],edges[1:-1],edges[2:]))
bank = np.maximum(0,np.minimum((freq-left)/(mid-left),(right-freq)/(right-mid))).astype('f')
window = np.hanning(400).astype('f')

def describe(power):
    log = np.log(power+1e-8)
    cep = dct(log,axis=1,norm='ortho')[:,:20]
    parts = [log.mean(0),log.std(0),np.abs(np.diff(log,axis=0)).mean(0)]
    for lag in (1,5,20):
        diff = cep[lag:]-cep[:-lag]
        parts.extend([diff.std(0),np.abs(diff).mean(0)])
    cov = np.cov(cep.T)
    parts.append(cov[np.triu_indices(len(cov))])
    return np.concatenate(parts).astype('f')

def extract(path):
    x,sr = sf.read(path,dtype='float32',always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x,16000,sr)
    if len(x)<16000:
        x = np.pad(x,(0,16000-len(x)))
    x /= max(np.std(x),1e-6)
    frames = np.lib.stride_tricks.sliding_window_view(x,400)[::320]
    power = (np.abs(rfft(frames*window,n=512))**2) @ bank.T
    # Estimate background separately for each mel band. Limit suppression to 10 dB.
    floor = np.partition(power,len(power)//5,axis=0)[len(power)//5]
    cleaned = np.maximum(power-1.5*floor,0.1*power)
    return np.stack([describe(power),describe(cleaned)])

if __name__=='__main__':
    df = pd.read_csv(DATA/'train.csv')
    with ThreadPoolExecutor(6) as pool:
        rows=[]
        for i,row in enumerate(pool.map(extract,[DATA/p for p in df.audio_path]),1):
            rows.append(row)
            if i%200==0: print(i,flush=True)
    assert np.isfinite(rows).all()
    np.savez(ROOT/'train_features.npz',X=np.stack(rows),ids=df.Id.to_numpy(str))
    print('Done',np.shape(rows))
