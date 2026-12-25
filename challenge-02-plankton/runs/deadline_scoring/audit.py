"""Check the extracted candidate against frozen validation results and train.sh."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "runs/replay_m64/extracted"
sys.path[:0] = [str(SRC),str(ROOT/"src")]
import common as C
from openset_eval import ku
from safetensors.torch import load_file

torch.set_num_threads(2)
cfg=json.loads((SRC/"configs/final.json").read_text())
expect=pd.read_csv(HERE/"confirmation.csv")
records=expect[expect.method.isin(["rel_maha+entropy",cfg["method"]])]
weights=load_file(str(SRC/"weights/model.safetensors"))
old=load_file(str(ROOT/"runs/final_v1/weights/model.safetensors"))
assert all(torch.equal(v,weights[k]) for k,v in old.items() if k.startswith("net."))
assert C.count_tensors(weights.values()) == 2939818
print("Network identical. 2,939,818 values.")
for (group,pair),sub in records.groupby(["group","pair"]):
    tag = "cx_s8f_oe_224_e80_fresh_s1" if group=="S8" else "s6f_ce_192_e80_fresh_s1"
    file=ROOT/"results"/f"{tag}_{pair}.npz"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==sub.iloc[0].sha256
    with np.load(file) as d:
        cls,ix=np.unique(d["y_fit"],return_inverse=True)
        f,l,x,h=[torch.tensor(d[k]).float() for k in ["f_fit","l_fit","f_eval","l_eval"]]
        y=d["y_eval"]
    C.N_CLS=len(cls)
    st=C.fit_stats(f,torch.tensor(ix).long())
    ref={k:torch.quantile(v,torch.linspace(0,1,201)) for k,v in C.raw_scores(f,l,st).items()}
    for row in sub.itertuples():
        thr=torch.quantile(C.method_score(f,l,st,row.method,ref),cfg["q"])
        reject=(C.method_score(x,h,st,row.method,ref)>thr).numpy()
        k,u=ku(y,np.where(reject,14,cls[h.argmax(1).numpy()]),cls)
        assert abs(k*u-row.score)<1e-8 and abs(float(thr)-row.cutoff)<1e-7, (group,pair,row.method,k*u,row.score)
print("All 20 scores and cutoffs match extracted ZIP code.")

# Only the disposable smoke copy uses fewer epochs and training examples.
with tempfile.TemporaryDirectory(dir=HERE) as tmp:
    root=Path(tmp)
    shutil.copytree(SRC,root/"code",ignore=shutil.ignore_patterns("weights","__pycache__"))
    cfg["epochs"]=1
    (root/"code/configs/final.json").write_text(json.dumps(cfg))
    train=pd.read_csv(ROOT/"data/train.csv").groupby("label").head(20)
    (root/"train").mkdir()
    train.to_csv(root/"train.csv",index=False)
    for i in train.id:
        image=f"{i}.png"
        (root/"train"/image).hardlink_to(ROOT/"data/train"/image)
    env=dict(os.environ,DATA_DIR=root.as_posix(),OUT_DIR=(root/"out").as_posix(),SEED="0",
             OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
    env["PATH"]=str(Path(sys.executable).parent)+os.pathsep+env["PATH"]
    subprocess.run([r"C:\Program Files\Git\bin\bash.exe","train.sh"],cwd=root/"code",env=env,check=True)
    smoke=load_file(str(root/"out/model.safetensors"))
    assert set(smoke)==set(weights)
    assert all(v.shape==weights[k].shape and torch.isfinite(v).all() for k,v in smoke.items())
    print("Offline train.sh smoke passed, 280 training images and one epoch.")
