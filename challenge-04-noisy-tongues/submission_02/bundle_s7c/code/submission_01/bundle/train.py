from audio_model import *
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
def read(starts):
    return audio[starts[:,None]+t].transpose(1,2).float()/7-18.5

def augment(a,b):
    x=read(a)
    rand=lambda:torch.rand(B,1,1,device=dev)
    eq=F.interpolate(torch.randn(B,1,6,device=dev),size=80,mode='linear',align_corners=False)
    x=x+eq.transpose(1,2)*.65+rand()*3-1.5
    x=torch.logaddexp(x,read(b)-rand()*4-2-20*(rand()>.4))
    x=front(x)
    x=x.masked_fill((freq[None,:,None]-rand()*80).abs()<rand()*5,0)
    return x.masked_fill((t-rand()*T).abs()<rand()*12,0)

def batches(seed):
    tr=np.arange(len(y))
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

def train(net,seed,key):
    batch,settings=batches(seed)
    inp=batch[0].clone()
    controls=settings[0].clone()
    lr,mix=controls.unbind()
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.02,fused=True,capturable=True)
    def iteration():
        a,b,i=inp.unbind()
        opt.zero_grad(set_to_none=True)
        x=augment(a,b)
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


if __name__=='__main__':
    out=Path(os.environ['OUT_DIR'])
    out.mkdir(exist_ok=True,parents=True)
    base=int(os.environ['SEED'])
    clips,x,targets=prepare(Path(os.environ['DATA_DIR']))
    fit_dsp(x,targets,out,base)
    if os.environ.get('STAGE7_DSP_ONLY')=='1':
        log('DSP-only stage 7: x-vectors skipped (the bundle never collects net0/net1)'); raise SystemExit(0)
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
