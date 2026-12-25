import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from prepare import R,np,pd
from compare import LANG,CATS,N,torch,nn
from torch.nn import functional as F

device='cuda'
d=pd.read_csv(R/'folds.csv')
y=torch.tensor([[LANG.index(a),CATS.index(b)] for a,b in zip(d.language,d.categories)],device=device)
lengths=[]
audio=[]
for key in d.Id:
    x=np.load(R/'mel'/(key+'.npy'))
    lengths.append(len(x))
    audio.append(x)
starts=torch.tensor(np.cumsum([0]+lengths[:-1]),device=device)
lengths=torch.tensor(lengths,device=device)
frames=torch.from_numpy(np.concatenate(audio)).to(device)
del audio
width=500
assert lengths.min()>=width-2
def crop(ids,pos,augment):
    span=lengths[ids]
    begin=((span-width).clamp(min=0)*pos).long()
    index=(torch.arange(width,device=device)+begin[:,None])%span[:,None]
    x=frames[starts[ids,None]+index].float().transpose(1,2)
    if augment:
        gain=torch.rand(len(ids),1,1,device=device)*2-1
        eq=F.interpolate(torch.randn(len(ids),1,6,device=device),size=48,mode='linear',align_corners=False)
        x=x+gain+eq.transpose(1,2)*.6
        background=x.mean((1,2),keepdim=True)-2-4*torch.rand_like(gain)
        x=torch.logaddexp(x,background+.3*torch.randn_like(x))
    return (x-.85*x.mean(2,keepdim=True))/3

def network():
    layers=[]
    channels=48
    for out in [64,96,128,128]:
        layers.extend([nn.Conv1d(channels,out,5,2,2,bias=False),nn.BatchNorm1d(out),nn.GELU()])
        channels=out
    return nn.Sequential(*layers,nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(128,17)).to(device)

pred=np.full((1,len(d),17),np.nan,dtype='f')
for fold in range(5):
    torch.manual_seed(42)
    train=torch.tensor(np.where(d.fold!=fold)[0],device=device)
    valid=torch.tensor(np.where(d.fold==fold)[0],device=device)
    net=network()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12)
    weights=[]
    for j,k in enumerate([5,12]):
        counts=torch.bincount(y[train,j],minlength=k).float().clamp(min=1)
        w=counts[y[train,j]].rsqrt()
        weights.append(w/w.mean())
    for epoch in range(12):
        sample=train[torch.multinomial(sum(weights).cpu(),3*len(train),replacement=True).to(device)]
        for ids in sample.split(96):
            out=net(crop(ids,torch.rand(len(ids),device=device),True))
            loss=.4*F.cross_entropy(out[:,:N],y[ids,0])+.6*F.cross_entropy(out[:,N:],y[ids,1])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if epoch%3==0: print(fold,epoch,loss.item())
    net.eval()
    with torch.no_grad():
        for ids in valid.split(96):
            pred[0,ids.cpu().numpy()]=torch.stack([net(crop(ids,p,False)) for p in np.linspace(0,1,7)]).mean(0).cpu().numpy()
    print(fold,loss.item())
assert np.isfinite(pred).all()
np.savez(R/'CNN.npz',ids=d.Id.to_numpy(str),logits=pred,seeds=[42])

