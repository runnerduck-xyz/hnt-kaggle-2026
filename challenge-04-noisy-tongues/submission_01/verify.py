"""Local validation only. No upload."""
import csv,hashlib,json,os,random,shutil,subprocess,sys,tempfile,zipfile
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parent
D=R.parent/'data'
B=R/'bundle'
sys.path.insert(0,str(B))
from predict import load_models,LANG,CATS
from safetensors.torch import load_file
import soundfile as sf
import numpy as np

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

files=['audio_model.py','train.py','predict.py','train.sh','predict.sh','README.md']
weights=['weights/'+k+'.safetensors' for k in ('net0','net1','dsp0','dsp1','dsp2')]
assert sorted(p.relative_to(B).as_posix() for p in B.rglob('*') if p.is_file())==sorted(files+weights)
frozen=json.loads((R/'frozen.json').read_text())
assert all(sha(B/k)==v for k,v in frozen.items())
nets,heads=load_models(B/'weights')
params=sum(p.numel() for m in nets+[a[0] for a in heads] for p in m.parameters())
scalars=sum(t.numel() for file in weights for t in load_file(str(B/file)).values())
assert params<=scalars<900000000
print('Trainable parameters',params,'stored scalars',scalars)
del nets,heads
archive=R/'bundle.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in files+weights:
        entry=zipfile.ZipInfo(name)
        entry.create_system=3
        entry.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
        z.writestr(entry,(B/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert all(z.read(k)==(B/k).read_bytes() for k in files+weights)
digest=sha(archive)
print('bundle SHA-256',digest)
(R/'bundle.sha256').write_text(digest+'  bundle.zip\n')
def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        return reader.fieldnames,list(reader)
def write(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['Id','audio_path'])
        w.writeheader()
        w.writerows(rows)
header,template=read(D/'sample_submission.csv')
_,test=read(D/'test.csv')
labels=json.loads((D/'label_map.json').read_text())
assert LANG==labels['languages'] and CATS==labels['categories']
assert header==['Id','language','categories'] and len(template)==len(test)==1414
assert {r['Id'] for r in template}=={r['Id'] for r in test}
def run(data,manifest,out):
    _,rows=read(manifest)
    env=dict(os.environ,DATA_DIR=str(data),TEST_CSV=str(manifest),OUT_CSV=str(out),WEIGHTS_DIR=str(B/'weights'))
    print('predict.sh',out.name)
    subprocess.run(['C:/Program Files/Git/bin/bash.exe',str(B/'predict.sh')],env=env,check=True)
    fields,pred=read(out)
    assert fields==header and len(pred)==len(rows)
    assert [r['Id'] for r in rows]==[r['Id'] for r in pred]
    assert all(len(r)==3 and r['language'] in LANG and r['categories'] in CATS for r in pred)
    lookup={r['Id']:(r['language'],r['categories']) for r in pred}
    assert len(lookup)==len(rows)
    return lookup
with tempfile.TemporaryDirectory(dir=R) as directory:
    tmp=Path(directory)
    (tmp/'test').mkdir()
    sf.write(tmp/'test/silent.wav',np.zeros(16000),16000)
    (tmp/'test/bad.opus').write_bytes(b'invalid')
    write(tmp/'fallback.csv',[dict(Id=k,audio_path='test/'+k) for k in ('silent.wav','bad.opus','missing.opus')])
    assert set(run(tmp,tmp/'fallback.csv',tmp/'check.csv').values())=={('ar','education')}
    base=run(D,D/'test.csv',R/'submission.csv')
    assert set(base)=={r['Id'] for r in template}
    rng=random.Random(42)
    rng.shuffle(test)
    write(tmp/'shuffled.csv',test)
    assert run(D,tmp/'shuffled.csv',tmp/'shuffle_out.csv')==base
    print('Shuffled matched',len(base))
    # Materialize only the randomly retained half, leaving source files intact.
    tmp=tmp/'half_data'
    (tmp/'test').mkdir(parents=True)
    keep=rng.sample(test,707)
    for r in keep:
        src=D/r['audio_path']
        assert src.parent==D/'test'
        shutil.copyfile(src,tmp/r['audio_path'])
    assert len(list((tmp/'test').iterdir()))==707
    write(tmp/'half.csv',keep)
    subset=run(tmp,tmp/'half.csv',tmp/'half_out.csv')
    assert all(base[i]==p for i,p in subset.items())
    print('Half matched',len(subset))
assert all(sha(B/k)==v for k,v in frozen.items()) and sha(archive)==digest
for j,keys in enumerate([LANG,CATS]):
    counts=Counter(pair[j] for pair in base.values())
    print({name:counts[name] for name in keys})
print('CSV SHA-256',sha(R/'submission.csv'))
print('PASS')

