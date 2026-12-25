"""Compare single-image rejection methods on identical held-out features."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bundle"))
import common as C

torch.set_num_threads(2)
BASE = "rel_maha+entropy"


def scores(f, l, y):
    n = len(y)
    st = C.fit_stats(f[:n], y)
    rs = C.raw_scores(f, l, st)
    z = F.normalize(f, dim=1)
    mu = st["stat_means"]
    cov = z[:n] - mu[y]
    global_mu = z[:n].mean(0)
    centers = F.normalize(mu, dim=1)
    sim = z @ centers.T
    for name, v in [("log",l), ("cos",sim)]:
        best, second = v.topk(2,1).values.T
        rs[name+"_gap"] = second-best
    rs["ang_log"] = -F.normalize(l-l.mean(1,keepdim=True),dim=1).max(1).values
    rs["norm"] = -f.norm(dim=1)
    rs["lognorm"] = -(l-l.mean(1,keepdim=True)).norm(dim=1)
    for r in [16,64,128]:
        basis = torch.linalg.eigh((z[:n]-global_mu).T @ (z[:n]-global_mu)).eigenvectors[:,:-r]
        rs[f"res{r}"] = ((z-global_mu)@basis).norm(dim=1)
    for r in [0.1, 0.5, 1.]:
        # Downweight covariance directions with unstable small eigenvalues.
        def dist(center, data):
            covmat = data.T @ data / len(data)
            reg = covmat + r*covmat.diag().mean()*torch.eye(data.shape[1])
            x = z[:,None,:]-center
            return ((x@torch.linalg.inv(reg))*x).sum(2)
        dc = dist(mu,cov)
        dg = dist(global_mu,z[:n]-global_mu)
        rs[f"rmd{r}"] = dc.min(1).values-dg[:,0]
        rs[f"ratio{r}"] = dc.min(1).values/dg[:,0].clamp_min(1e-6)
        rs[f"gap{r}"] = -dc.neg().topk(2,dim=1).values.diff(dim=1).flatten().neg()
    # Norm-discounted maximum logit, with the scale shared by all classes.
    rs["scaled"] = -l.max(1).values / f.norm(dim=1).clamp_min(1e-6)
    ref = {k:torch.quantile(v[:n],torch.linspace(0,1,201)) for k,v in rs.items()}
    p = {k:torch.searchsorted(ref[k],v.contiguous()).float()/201 for k,v in rs.items()}
    base = C.method_score(f,l,st,BASE,ref)
    yield BASE, base
    for key in rs:
        if key in ("cac_gamma","cac_mind","msp"):
            continue
        yield BASE+"+"+key,(2*base+p[key])/3
        if key.startswith("rmd"):
            yield key+"+entropy",(p[key]+p["entropy"])/2


def evaluate(path,source):
    with np.load(path) as d:
        f,l = [torch.from_numpy(np.concatenate([d[k+"_fit"],d[k+"_eval"]])).float() for k in ("f","l")]
        cls, y = np.unique(d["y_fit"],return_inverse=True)
        truth = d["y_eval"]
    C.N_CLS = len(cls)
    n = len(y)
    pred = cls[l[n:].argmax(1).numpy()]
    for method,s in scores(f,l,torch.tensor(y)):
        thr = torch.quantile(s[:n],.92)
        out = np.where(s[n:].numpy()>thr.item(),14,pred)
        a = np.bincount(truth*15+out,minlength=225).reshape(15,15)
        f1 = 2*np.diag(a)/(a.sum(0)+a.sum(1)).clip(min=1)
        k,u = f1[cls].mean(),f1[14]
        yield dict(source=source,split=path.stem,method=method,K=k,U=u,score=k*u)


if __name__=="__main__":
    rows=[]
    for run,tag in [("s6","cx_s6_ce_192_e80_std_s0"),("s4","s4_oe_std_s0")]:
        files=sorted((ROOT/"results").glob(tag+"_*.npz"))
        assert len(files)==7
        for path in files:
            rows.extend(evaluate(path,run))
    df = pd.DataFrame(rows)
    df["gain"] = df.score - df.split.map(df[df.method==BASE].set_index("split").score)
    df.to_csv(HERE/"dev.csv",index=False)
    print(df.groupby(["method","source"]).gain.mean().unstack().join(
        df.groupby("method").agg(mean=("gain","mean"),worst=("gain","min"),wins=("gain",lambda x:(x>0).sum()))
    ).sort_values("mean",ascending=False).round(5).to_string())
