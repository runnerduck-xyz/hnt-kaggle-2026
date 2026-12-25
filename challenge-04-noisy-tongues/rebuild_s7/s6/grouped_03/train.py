from model import *
import gc, math,json
from safetensors.torch import save_file,load_file
D=R.parent/'grouped_02'
length=np.load(D/'lengths.npy')
assert len(length)==n and np.array_equal(np.load(D/'net.npz')['ids'],ids)
offset=np.cumsum(np.r_[0,length[:-1]])
T=200
B=24
steps=20000
assert length.min()>=T
cache=np.memmap(D/'mel.bin',mode='c',dtype='uint8').reshape(-1,80)
assert len(cache)==length.sum()
audio=torch.from_numpy(cache).cuda()
del cache
t=torch.arange(T,device=dev)
freq=torch.arange(80,device=dev)
lag=t[None,:]-t[:,None]
ema=.05*.95**lag.clamp(min=0)*(lag>=0)
ema[0]=.95**t
Y=torch.tensor(y,device=dev)

def read(starts):
    return audio[starts[:,None]+t].transpose(1,2).float()/7-18.5

def front(x,arm):
    if arm!='pcen':
        return (x-.9*x.mean(2,keepdim=True))/3
    p=torch.exp(x)
    background=p@ema
    return 2*((p*(1e-6+background).pow(-.98)+2).sqrt()-math.sqrt(2))-.5

def augment(a,b,arm):
    x=read(a)
    rand=lambda:torch.rand(B,1,1,device=dev)
    eq=F.interpolate(torch.randn(B,1,6,device=dev),size=80,mode='linear',align_corners=False)
    x=x+eq.transpose(1,2)*.65+rand()*3-1.5
    x=torch.logaddexp(x,read(b)-rand()*4-2-20*(rand()>.4))
    x=front(x,arm)
    x=x.masked_fill((freq[None,:,None]-rand()*80).abs()<rand()*5,0)
    return x.masked_fill((t-rand()*T).abs()<rand()*12,0)

def batches(f,seed):
    tr=np.flatnonzero(fold!=f)
    rng=np.random.default_rng(seed)
    prob=(np.array([.30,.30,.05,.30,.05])/np.bincount(y[tr]))[y[tr]]
    i=rng.choice(tr,(steps,B),p=prob/prob.sum())
    j=rng.choice(tr,(steps,B))
    crop=lambda ix:offset[ix]+rng.integers(0,length[ix]-T+1)
    batch=np.stack([crop(i),crop(j),i],axis=1)
    mix=np.minimum(.5,rng.beta(.3,.3,steps))*(rng.random(steps)<.5)
    s=np.arange(1,steps+1)
    lr=np.where(s<=1000,.001*s/1000,.00001+.000495*(1+np.cos(np.pi*(s-1000)/19000)))
    return torch.tensor(batch,device=dev),torch.tensor(np.stack([lr,mix],1),dtype=torch.float32,device=dev)

def train(net,arm,f,seed,key):
    batch,settings=batches(f,seed)
    inp=batch[0].clone()
    controls=settings[0].clone()
    lr,mix=controls.unbind()
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.02,fused=True,capturable=True)
    def iteration():
        a,b,i=inp.unbind()
        opt.zero_grad(set_to_none=True)
        x=augment(a,b,arm)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,_=net(x*(1-mix)+mix*x.roll(1,0))
            labels=Y[i]
            value=(1-mix)*F.cross_entropy(z,labels,label_smoothing=.04)+mix*F.cross_entropy(z,labels.roll(1),label_smoothing=.04)
        value.backward()
        opt.step()
        return value.detach()
    begin=time.perf_counter()
    for s in range(5):
        inp.copy_(batch[s])
        controls.copy_(settings[s])
        loss=iteration()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_loss=iteration()
    for s in range(5,steps):
        inp.copy_(batch[s])
        controls.copy_(settings[s])
        graph.replay()
        if s+1 in (20,100,250,500) or (s+1)%1000==0:
            v=static_loss.item()
            assert math.isfinite(v) and int(next(iter(opt.state.values()))['step'].item())==s+1
            log(key,'step',s+1,'loss',round(v,5),'lr',float(lr),'sec',round(time.perf_counter()-begin,2))
    torch.cuda.synchronize()
    assert all(torch.isfinite(p).all() for p in net.parameters())

def embed(net,arm,key):
    net.requires_grad_(False).eval()
    starts=[]
    for i in range(n):
        last=length[i]-T
        starts.append(offset[i]+np.unique(np.r_[np.arange(0,last,100),last]))
    gathered=torch.tensor(np.concatenate(starts),device=dev)
    bounds=np.cumsum([0]+list(map(len,starts)))
    out=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for a in range(0,n,32):
            part=gathered[bounds[a]:bounds[min(a+32,n)]]
            reps=[]
            for s in part.split(128):
                z,v=net(front(read(s),arm))
                reps.append(torch.cat([z,v],1).cpu())
            for row in torch.cat(reps).split(list(map(len,starts[a:a+32]))):
                out.append(torch.cat([row.mean(0),row[:,5:].std(0,unbiased=False)]).numpy())
    z=np.stack(out)
    assert np.isfinite(z).all()
    tmp=R/(key+'.part.npz')
    np.savez(tmp,ids=ids,language=z[:,:5],embedding=z[:,5:],count=np.diff(bounds))
    tmp.replace(R/(key+'.npz'))

def run(arm,f,seed):
    guard()
    key=f'{arm}_{f}_{seed}'
    if (R/(key+'.json')).exists(): return
    torch.manual_seed(seed)
    net=(SplitCNN() if arm=='cnn' else XVector()).cuda()
    params=sum(p.numel() for p in net.parameters())
    log(key,'params',params,'steps',steps,'batch',B)
    path=R/(key+'.safetensors')
    a,b,cuda_end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    if path.exists():
        net.load_state_dict(load_file(str(path)))
        log(key,'resuming embedding')
    else:
        train(net,arm,f,seed,key)
        tmp=path.with_suffix('.tmp')
        save_file(net.state_dict(),str(tmp))
        tmp.replace(path)
    b.record()
    embed(net,arm,key)
    cuda_end.record()
    cuda_end.synchronize()
    meta=dict(key=key,arm=arm,fold=f,seed=seed,steps=steps,params=params,batch=B,
              training_seconds=a.elapsed_time(b)/1000,embedding_seconds=b.elapsed_time(cuda_end)/1000)
    log(meta)
    (R/(key+'.json')).write_text(json.dumps(meta))

if __name__=='__main__':
    log(torch.cuda.get_device_name(),torch.__version__)
    arms=['cnn'] if '--cnn' in sys.argv else ['logmel','pcen']
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for seed in [42,43]:
            for f in range(5):
                for arm in arms:
                    run(arm,f,seed)
                    gc.collect()
                    torch.cuda.empty_cache()
    log('finished',arms)
