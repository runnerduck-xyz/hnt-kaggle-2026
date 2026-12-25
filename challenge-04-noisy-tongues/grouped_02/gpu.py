from common import *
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
        self.c=nn.Linear(384,12)
    def forward(self,x):
        h=self.body(x)
        w=self.att(h).float().softmax(-1)
        z=self.expand(h).float()
        m=(z*w).sum(-1)
        s=((z.square()*w).sum(-1)-m.square()).clamp_min(1e-5).sqrt()
        v=self.embed(torch.cat([m,s],1))
        return torch.cat([self.l(v),self.c(v)],1).float()

length=np.load(R/'lengths.npy')
offset=np.cumsum(np.r_[0,length[:-1]])
cache=np.memmap(R/'mel.bin',mode='c',dtype='uint8').reshape(-1,80)
assert len(cache)==length.sum()
audio=torch.from_numpy(cache).to(dev)
del cache
T=160
L=torch.tensor(length,device=dev)
O=torch.tensor(offset,device=dev)
t=torch.arange(T,device=dev)
freq=torch.arange(80,device=dev)
def crop(i):
    return O[i]+(torch.rand(i.size(),device=dev)*(L[i]-T+1)).long()
def read(starts):
    return audio[starts[:,None]+t].transpose(1,2).float()/7-18.5
def norm(x):
    return (x-.9*x.mean(2,keepdim=True))/3
def aug(i,noise):
    x=read(crop(i))
    b=len(i)
    rand=lambda:torch.rand(b,1,1,device=dev)
    eq=F.interpolate(torch.randn(b,1,6,device=dev),size=80,mode='linear',align_corners=False)
    x=x+eq.transpose(1,2)*.65+rand()*3-1.5
    x=torch.logaddexp(x,read(crop(noise))-rand()*4-2-20*(rand()>.4))
    x=norm(x)
    x=x.masked_fill((freq[None,:,None]-rand()*80).abs()<rand()*5,0)
    return x.masked_fill((t-rand()*T).abs()<rand()*12,0)

def infer(net,va):
    net.eval()
    starts=[]
    for i in va:
        end=length[i]-T
        starts.append(offset[i]+np.unique(np.r_[np.arange(0,end,80),end]))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        out=torch.cat([net(norm(read(s))).cpu() for s in torch.tensor(np.concatenate(starts),device=dev).split(192)])
    return np.stack([z.mean(0).numpy() for z in out.split(list(map(len,starts)))])

Y=torch.tensor(np.column_stack([y,c]),device=dev)
pred=np.full((n,17),np.nan,dtype='f')
log(torch.cuda.get_device_name(),torch.__version__)
for f in range(5):
    guard()
    if (R/f'net{f}.npy').exists():
        pred[fold==f]=np.load(R/f'net{f}.npy')
        continue
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    net=XVector().cuda()
    log('fold',f,'params',sum(p.numel() for p in net.parameters()),'epochs 60')
    tr=np.flatnonzero(fold!=f)
    va=np.flatnonzero(fold==f)
    count=np.bincount(y[tr])
    mass=np.array([.30,.30,.05,.30,.05])
    prob=(mass/count)[y[tr]]
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,epochs=60,steps_per_epoch=20,pct_start=.1)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for e in range(60):
        idx=torch.tensor(rng.choice(tr,(20,128),p=prob/prob.sum()),device=dev)
        other=torch.tensor(rng.choice(tr,(20,128)),device=dev)
        for i,j in zip(idx,other):
            x=aug(i,j)
            mix=float(min(.5,rng.beta(.3,.3))) if rng.random()<.5 else 0.
            if mix: x=x*(1-mix)+mix*x.roll(1,0)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(x)
                def loss(labels):
                    return .55*F.cross_entropy(z[:,:5],labels[:,0],label_smoothing=.04)+.45*F.cross_entropy(z[:,5:],labels[:,1],label_smoothing=.04)
                value=(1-mix)*loss(Y[i])+mix*loss(Y[i].roll(1,0))
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            sched.step()
        if e%5==0 or e==59: log(f,e+1,value.item())
    pred[va]=infer(net,va)
    b.record()
    b.synchronize()
    assert np.isfinite(pred[va]).all()
    np.save(R/f'net{f}.npy',pred[va])
    log('fold',f,'GPU elapsed seconds',a.elapsed_time(b)/1000)
save('net',pred)
