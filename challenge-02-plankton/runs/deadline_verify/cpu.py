"""Replay disjoint test lists on CPU and compare every ID with the frozen GPU CSV."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

root=Path(__file__).resolve().parents[2]
run=root/"runs/replay_m64"
dest=run/"cpu"
dest.mkdir(exist_ok=False)
source=run/"extracted"
env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
         OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
with (run/"pred_full.csv").open() as s:
    items=list(csv.DictReader(s))
assert len(items)==len({r["id"] for r in items})==3000


def check(i):
    subset=items[i::3]
    ids=dest/f"ids_{i}.csv"
    path=dest/f"pred_{i}.csv"
    with ids.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id"])
        w.writerows([[row["id"]] for row in subset])
    subprocess.run([sys.executable,"-B","predict.py","--data",root/"data","--test-csv",ids,
                    "--weights",source/"weights","--out",path],env=env,cwd=source,check=True)
    with path.open() as f:
        observed=list(csv.DictReader(f))
    assert [r["id"] for r in observed]==[r["id"] for r in subset]
    return sum(a!=b for a,b in zip(observed,subset))


with ThreadPoolExecutor(max_workers=3) as pool:
    errors=list(pool.map(check,range(3)))
print("CPU versus GPU mismatches by third", errors)
assert sum(errors)==0
print("Full reference LF SHA-256",hashlib.sha256((run/"pred_full.csv").read_text().encode()).hexdigest())
