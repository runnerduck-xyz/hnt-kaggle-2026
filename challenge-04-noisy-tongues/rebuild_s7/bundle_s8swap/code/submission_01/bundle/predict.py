"""Independent, deterministic inference. The test CSV may be any subset or order."""
from audio_model import *
from safetensors.torch import load_file

def load_models(folder):
    nets,mlps=[],[]
    for i in range(2):
        net=XVector()
        net.load_state_dict(load_file(str(folder/f'net{i}.safetensors')))
        nets.append(net.eval().to(device))
    for i in range(3):
        state=load_file(str(folder/f'dsp{i}.safetensors'))
        mean,scale=state.pop('mean'),state.pop('scale')
        net=model(len(mean))
        net.load_state_dict(state)
        mlps.append((net.eval(),mean,scale))
    return nets,mlps

def read_audio(path):
    try:
        return extract(path)
    except (sf.LibsndfileError,OSError,EOFError,ValueError):
        return None

@torch.inference_mode()
def predict(item,nets,mlps):
    if item is None:
        return 'ar','education'
    mel_values,desc=item
    if len(mel_values)<T:
        mel_values=np.pad(mel_values,((0,T-len(mel_values)),(0,0)),mode='wrap')
    last=len(mel_values)-T
    starts=np.unique(np.r_[np.arange(0,last,100),last])
    windows=mel_values[starts[:,None]+np.arange(T)]
    x=front(torch.from_numpy(windows).to(device).transpose(1,2).float()/7-18.5)
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        language=torch.stack([net(x)[0].mean(0) for net in nets]).mean(0)
    z=torch.from_numpy(desc)
    category=torch.stack([net(((z-mean)/scale).clamp(-6,6)[None])[0,N:] for net,mean,scale in mlps]).mean(0)
    assert torch.isfinite(language).all() and torch.isfinite(category).all()
    return LANG[language.argmax().item()],CATS[category.argmax().item()]

device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if __name__=='__main__':
    data=Path(os.environ['DATA_DIR'])
    nets,mlps=load_models(Path(os.environ['WEIGHTS_DIR']))
    with open(os.environ['TEST_CSV'],encoding='utf-8-sig') as fp:
        rows=list(csv.DictReader(fp))
    assert len({row['Id'] for row in rows})==len(rows)
    fallback=0
    with open(os.environ['OUT_CSV'],'w',newline='',encoding='utf8') as fp, ThreadPoolExecutor(4) as pool:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(['Id','language','categories'])
        for start in range(0,len(rows),64):
            part=rows[start:start+64]
            paths=[data/(row.get('audio_path') or ('test/'+row['Id'].split('_')[-1]+'.opus')) for row in part]
            for row,item in zip(part,pool.map(read_audio,paths)):
                fallback+=int(item is None)
                writer.writerow([row['Id'],*predict(item,nets,mlps)])
            if start%320==0: log('rows',start+len(part))
    log('finished',len(rows),'fallback',fallback)
