"""Frozen paired comparisons. Only training-set holdouts, no competition test files."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "bundle"), str(ROOT / "src")]
import common as C
from openset_eval import ku
from calibration import fit_extra, class10

torch.set_num_threads(2)
BASE = "rel_maha+entropy"
METHODS = [BASE, BASE+"+m64", "class10"]


def evaluate(path, group):
    with np.load(path) as data:
        cls, ix = np.unique(data["y_fit"], return_inverse=True)
        truth = data["y_eval"]
        f, l = [torch.from_numpy(np.concatenate([data[k+"_fit"], data[k+"_eval"]])).float()
                for k in ("f","l")]
    pair = tuple(map(int,path.stem.split("_")[-2:]))
    assert set(cls) == set(range(14))-set(pair)
    assert set(truth) == set(cls)|{14} and l.shape[1] == len(cls)
    assert len(ix)+len(truth)==len(f)==len(l)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    n = len(ix)
    C.N_CLS = len(cls)
    labels = torch.tensor(ix).long()
    pred = cls[l[n:].argmax(1).numpy()]
    unk = truth == 14
    rare = np.isin(truth, [8,9,12,13])
    for method in METHODS:
        st = C.fit_stats(f[:n],labels)
        fit_extra(f[:n],l[:n],labels,st,method,C.raw_scores)
        rs = C.raw_scores(f,l,st)
        if "stat_radii" in st:
            dz = torch.nn.functional.normalize(f, dim=1)[:,None,:]-st["stat_means"][None]
            ds = torch.einsum("bcd,de,bce->bc",dz,st["stat_prec"],dz)
            rs["m64"] = (ds/st["stat_radii"]).min(1).values
        ref = {k:torch.quantile(v[:n],torch.linspace(0,1,201)) for k,v in rs.items()}
        if method == "class10":
            rank = class10(l,rs,ref,st)
        else:
            rank = torch.stack([torch.searchsorted(ref[k],rs[k].contiguous()).float()/201
                                for k in method.split("+")]).mean(0)
        if method == BASE:
            assert torch.equal(rank,C.method_score(f,l,st,method,ref))
        cutoff = torch.quantile(rank[:n],.92).item()
        reject = rank[n:].numpy() > cutoff
        out = np.where(reject,14,pred)
        k,u = ku(truth,out,cls)
        if method == BASE:
            base = k*u
        yield dict(group=group,pair="%d_%d"%pair,method=method,score=k*u,K=k,U=u,
                   gain=k*u-base,rare_fr=reject[rare].mean(),common_fr=reject[~(rare|unk)].mean(),
                   recall=reject[unk].mean(),closed=(pred[~unk]==truth[~unk]).mean(),
                   cutoff=cutoff,sha256=digest)


if __name__ == "__main__":
    rows=[]
    for group,tag,count in [("S8","cx_s8f_oe_224_e80_fresh_s1",7),("S6","s6f_ce_192_e80_fresh_s1",3)]:
        files=sorted((ROOT/"results").glob(tag+"_*.npz"))
        assert len(files)==count
        for path in files:
            rows.extend(evaluate(path,group))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"confirmation.csv",index=False)
    print(df.pivot(index=["group","pair"],columns="method",values="score").round(6))
    print(df.groupby(["group","method"]).agg(mean=("score","mean"),worst=("score","min"),
          gain=("gain","mean"),wins=("gain",lambda d:(d>0).sum()),K=("K","mean"),U=("U","mean"),
          rare=("rare_fr","mean"),common=("common_fr","mean"),recall=("recall","mean"),
          closed=("closed","mean")).round(6).to_string())
