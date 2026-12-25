import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from scipy.fft import rfft, dct
from scipy.signal import resample_poly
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


import csv,time,math
from scipy.fft import irfft
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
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

edges=np.geomspace(740,8600,82)-700
f=np.fft.rfftfreq(512,1/16000)
a,b,h=[v[:,None] for v in [edges[:-2],edges[1:-1],edges[2:]]]
mel=np.maximum(0,np.minimum((f-a)/(b-a),(h-f)/(h-b))).astype('f')

def extract(path):
    x,sr=sf.read(path,dtype='float32',always_2d=True)
    x=x.mean(1)
    if not x.size or not np.isfinite(x).all() or abs(x).max()<1e-10:
        return None
    if sr!=16000: x=resample_poly(x,16000,sr)
    if len(x)<16000: x=np.pad(x,(0,16000-len(x)))
    x/=max(x.std(),1e-6)
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::320]
    spectrum=abs(rfft(frames*window,n=512))**2
    p=spectrum@bank.T
    floor=np.partition(p,len(p)//5,axis=0)[len(p)//5]
    clean=np.maximum(p-1.5*floor,.1*p)
    desc=np.r_[describe(clean)[48:],dsp(x,clean)].astype('f')
    z=np.log(1e-8+spectrum@mel.T)
    return np.rint(np.clip((z+18.5)*7,0,255)).astype('uint8'),desc

def log(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)
def front(x):return (x-.9*x.mean(2,keepdim=True))/3
T=200
import torch
from torch import nn
import torch.nn.functional as F
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
dev='cuda'
class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.f=nn.Sequential(nn.Conv1d(256,256,3,padding=d,dilation=d,bias=False),
            nn.BatchNorm1d(256),nn.ReLU(),nn.Conv1d(256,256,3,padding=1,bias=False),nn.BatchNorm1d(256))
    def forward(self,x):
        return F.relu(x+self.f(x))

class XVector(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(80,256,7,stride=2,padding=3,bias=False),
            nn.BatchNorm1d(256),nn.ReLU(),Residual(1),Residual(2),Residual(3))
        self.expand=nn.Sequential(nn.Conv1d(256,1024,1),nn.BatchNorm1d(1024),nn.ReLU())
        self.att=nn.Sequential(nn.Conv1d(256,64,1),nn.Tanh(),nn.Conv1d(64,1,1))
        self.embed=nn.Sequential(nn.BatchNorm1d(2048),nn.Linear(2048,1536),nn.BatchNorm1d(1536),
            nn.ReLU(),nn.Dropout(.35),nn.Linear(1536,384),nn.BatchNorm1d(384))
        self.l=nn.Linear(384,5)

    def forward(self,x):
        h=self.body(x)
        w=self.att(h).float().softmax(-1)
        z=self.expand(h).float()
        m=(z*w).sum(-1)
        s=((z.square()*w).sum(-1)-m.square()).clamp_min(1e-5).sqrt()
        v=self.embed(torch.cat([m,s],1))
        return self.l(v).float(),v.float()


LANG = 'ar en es fr zu'.split()
CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
        'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
N = len(LANG)

def model(width):
    return nn.Sequential(nn.Linear(width,256),nn.LayerNorm(256),nn.GELU(),
                         nn.Dropout(.35),nn.Linear(256,128),nn.GELU(),
                         nn.Dropout(.2),nn.Linear(128,N+len(CATS)))

def fit(x,y,seed):
    torch.manual_seed(seed)
    net = model(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.002, weight_decay=.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
    losses = [nn.CrossEntropyLoss(weight=torch.bincount(t,minlength=k).float().clamp(min=1)**(-.5))
              for t,k in zip(y.T,[N,len(CATS)])]
    for epoch in range(24):
        for ix in torch.randperm(len(x)).split(128):
            out = net(x[ix])
            loss = .4*losses[0](out[:,:N],y[ix,0])+.6*losses[1](out[:,N:],y[ix,1])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return net.eval()

