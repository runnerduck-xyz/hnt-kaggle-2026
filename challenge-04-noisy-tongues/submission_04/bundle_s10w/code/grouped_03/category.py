from common import *
import torch
from torch import nn
from scipy.special import softmax
from safetensors.torch import save_file,load_file
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def features(a):
    extra=np.load(R/'features.npz')
    assert np.array_equal(a['ids'],ids) and np.array_equal(extra['ids'],ids)
    assert a['embedding'].shape==(n,768) and (a['count']>1).all()
    return np.column_stack([a['embedding'],extra['x'],softmax(a['language'],axis=1)]).astype('f')

def head(width):
    return nn.Sequential(nn.Linear(width,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.45),
                         nn.Linear(256,128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,12))

def fit(x,f,seed,steps=600):
    torch.manual_seed(seed)
    tr=fold!=f
    mean=x[tr].mean(0)
    scale=x[tr].std(0).clip(min=1e-5)
    z=torch.from_numpy(((x-mean)/scale).clip(-6,6))
    cat=torch.tensor(c,dtype=torch.long)
    net=head(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    support=np.bincount(c[tr],minlength=12)
    assert support.min()>0
    samples=torch.multinomial(torch.tensor(tr/support[c]),steps*96,replacement=True).view(steps,96)
    for ix in samples:
        loss=nn.functional.cross_entropy(net(z[ix]),cat[ix],label_smoothing=.035)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad(): result=net(z[~tr]).numpy()
    return result,dict(**net.state_dict(),mean=torch.from_numpy(mean),scale=torch.from_numpy(scale))

def process(arm,f,seed):
    guard()
    key=f'{arm}_{f}_{seed}'
    dest=R/('clip_'+key+'.npz')
    if dest.exists(): return
    x=features(np.load(R/(key+'.npz')))
    z,weights=fit(x,f,seed)
    path=R/('clip_'+key+'.safetensors')
    save_file(weights,str(path))
    state=load_file(str(path))
    scale,mean=state.pop('scale'),state.pop('mean')
    net=head(x.shape[1]).eval()
    net.load_state_dict(state)
    with torch.no_grad():
        replay=net(((torch.from_numpy(x[fold==f])-mean)/scale).clamp(-6,6)).numpy()
    np.testing.assert_allclose(replay,z,atol=1e-5)
    assert np.isfinite(z).all()
    temp=dest.with_suffix('.part.npz')
    np.savez(temp,ids=ids[fold==f],category=z)
    temp.replace(dest)
    log('clip',key,'steps 600 batch 96 params',sum(p.numel() for p in net.parameters()))
