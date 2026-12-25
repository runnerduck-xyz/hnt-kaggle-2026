"""Re-evaluate the two frozen scoring rules on all eligible local scratch caches."""
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'runs/replay_m64/extracted'))
import common as C

TAGS = ['s1_ce_std_s0','s2_logitnorm_std_s0','cx_s3_cosine_std_s0',
        's4_oe_std_s0','cx_cac128_std_s0','cx_s6_ce_192_e80_std_s0',
        's6f_ce_192_e80_fresh_s1','cx_s8f_oe_224_e80_fresh_s1','cx_s12_oe_224_wide_std_s0']


@torch.no_grad()
def compare(path):
    with np.load(path) as d:
        classes,labels=np.unique(d["y_fit"],return_inverse=True)
        truth=d["y_eval"]
        x,lg,v,h=[torch.tensor(d[k],device="cuda",dtype=torch.float32)
                  for k in ("f_fit","l_fit","f_eval","l_eval")]
    C.N_CLS=len(classes)
    assert C.N_CLS==12 and lg.shape[1]==12
    assert set(classes)|{14}==set(truth)
    assert set(range(14))-set(classes)==set(map(int,path.stem.split("_")[-2:]))
    st=C.fit_stats(x,torch.tensor(labels,device="cuda").long())
    raw=C.raw_scores(x,lg,st)
    curves={k:torch.quantile(s,torch.linspace(0,1,201,device="cuda")) for k,s in raw.items()}
    pred=classes[h.argmax(1).cpu().numpy()]
    scores=[]
    for method in ["rel_maha+entropy","rel_maha+entropy+m64"]:
        train=C.method_score(x,lg,st,method,curves)
        thr=torch.quantile(train,.92)
        val=C.method_score(v,h,st,method,curves)
        assert torch.isfinite(val).all() and torch.isfinite(thr)
        reject=(val>thr).cpu().numpy()
        cm=np.bincount(truth*15+np.where(reject,14,pred),minlength=225).reshape(15,15)
        f1=2*cm.diagonal()/(cm.sum(0)+cm.sum(1)).clip(min=1)
        scores.append(f1[classes].mean()*f1[14])
    return scores


if __name__=="__main__":
    print(torch.cuda.get_device_name())
    with (HERE/"gpu_audit.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["tag","fold","sha256","v1_rule","m64_rule","gain"])
        for tag in TAGS:
            results=[]
            for path in sorted((ROOT/"results").glob(tag+"_*.npz")):
                a,b=compare(path)
                results.append([a,b])
                out.writerow([tag,path.stem,hashlib.sha256(path.read_bytes()).hexdigest(),a,b,b-a])
            a,b=np.array(results).T
            print(tag,len(a),round(a.mean(),6),round(b.mean(),6),round((b-a).mean(),6),int((b>a).sum()))
