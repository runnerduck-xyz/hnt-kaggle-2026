from pathlib import Path
R=Path(__file__).resolve().parent
B=R/'bundle'
def read(path):return (R.parent/path).read_text(encoding='utf-8-sig')
def write(file,text):(B/file).write_text(text,encoding='utf8',newline='\n')
for key in ['train','predict']:
    write(key+'.sh','#!/bin/bash\nset -euo pipefail\nexec python -B -u "$(dirname "$0")/'+key+'.py"\n')
s=read('comparison/features.py')
s=s[s.index('import os'):s.index('import pandas')]+s[s.index('freq ='):s.index('def extract')]
s+='\nimport csv,time,math\nfrom scipy.fft import irfft\nfrom scipy.signal import find_peaks\nfrom scipy.ndimage import gaussian_filter1d\nos.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"\n'
a=read('grouped_01/prepare.py')
s+=a[a.index('def dsp'):a.index('def extract')]
a=read('grouped_02/cache.py')
s+=a[a.index('edges='):a.index('win=')]
s+="""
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
"""
a=read('grouped_03/model.py')
s+=a[a.index('import torch'):a.index('class SplitCNN')]
a=read('comparison/compare.py')
s+=a[a.index('LANG ='):a.index('def score')]
write('audio_model.py',s)
a=read('grouped_03/train.py')
tr="""from audio_model import *
from safetensors.torch import save_file

def prepare(data):
    with (data/'train.csv').open(encoding='utf-8-sig') as fh:
        rows=list(csv.DictReader(fh))
    targets,clips,desc=[],[],[]
    with ThreadPoolExecutor(5) as pool:
        for row,item in zip(rows,pool.map(extract,[data/r['audio_path'] for r in rows])):
            if item is None:
                log('excluded silent',row['Id'])
                continue
            targets.append([LANG.index(row['language']),CATS.index(row['categories'])])
            clips.append(item[0])
            desc.append(item[1])
            if len(clips)%500==0: log('loaded',len(clips))
    assert len(clips)==3113
    log('non-silent',len(clips))
    return clips,torch.from_numpy(np.stack(desc)),torch.tensor(targets,dtype=torch.long)

def fit_dsp(x,targets,out,base):
    torch.set_num_threads(2)
    mean=x.mean(0)
    scale=x.std(0).clamp(min=1e-6)
    z=((x-mean)/scale).clamp(-6,6)
    for i in range(3):
        net=fit(z,targets,base+i)
        save_file(dict(**net.state_dict(),mean=mean,scale=scale),str(out/f'dsp{i}.safetensors'))
        log('DSP',base+i,'epochs 24 params',sum(p.numel() for p in net.parameters()))

B=24
steps=20000
"""
tr+=a[a.index('def read('):a.index('def front(')]
tr+=a[a.index('def augment'):a.index('def embed')].replace('np.flatnonzero(fold!=f)','np.arange(len(y))').replace('def batches(f,seed)','def batches(seed)').replace('batches(f,seed)','batches(seed)').replace('def train(net,arm,f,seed,key)','def train(net,seed,key)').replace('augment(a,b,arm)','augment(a,b)').replace('front(x,arm)','front(x)')
tr+="""
if __name__=='__main__':
    out=Path(os.environ['OUT_DIR'])
    out.mkdir(exist_ok=True,parents=True)
    base=int(os.environ['SEED'])
    clips,x,targets=prepare(Path(os.environ['DATA_DIR']))
    fit_dsp(x,targets,out,base)
    torch.set_num_threads(1)
    length=np.array(list(map(len,clips)))
    offset=np.cumsum(np.r_[0,length[:-1]])
    y=targets[:,0].numpy()
    Y=torch.tensor(y,device=dev)
    audio=torch.empty((length.sum().item(),80),dtype=torch.uint8,device=dev)
    for pos,clip in zip(offset,clips):
        audio[pos:pos+len(clip)].copy_(torch.from_numpy(clip))
    del clips
    t=torch.arange(T,device=dev)
    freq=torch.arange(80,device=dev)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(2):
            torch.manual_seed(base+i)
            net=XVector().cuda()
            log('xvector',base+i,'params',sum(p.numel() for p in net.parameters()))
            train(net,base+i,'seed'+str(base+i))
            save_file(net.state_dict(),str(out/f'net{i}.safetensors'))
            log('saved',i)
    log('training complete')
"""
write('train.py',tr)
