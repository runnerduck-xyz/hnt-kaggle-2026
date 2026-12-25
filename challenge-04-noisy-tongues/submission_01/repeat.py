import sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'bundle'))
from train import prepare,fit_dsp
from safetensors.torch import load_file
import torch
out=root/'repeat'
out.mkdir(exist_ok=True)
clips,x,y=prepare(root.parent/'data')
del clips
fit_dsp(x,y,out,42)
for file in out.glob('*.safetensors'):
    original=load_file(str(root/'bundle/weights'/file.name))
    other=load_file(str(file))
    assert original.keys()==other.keys()
    diff=max((other[k]-original[k]).abs().max().item() for k in original)
    print(file.name,'max abs difference',diff)
    for k in original: torch.testing.assert_close(original[k],other[k],atol=1e-6,rtol=1e-5)
print('PASS')
