"""Build kaggle/scratch_runs.ipynb from the local src files (exact same code).

The notebook writes src/openset_eval.py and src/scratch_eval.py into
/kaggle/working, links the attached competition data as data/, then runs one
scratch_eval job per GPU in parallel and prints their summaries.

Usage: python src/make_kaggle_nb.py "<args job 1>" "<args job 2>"
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
jobs = sys.argv[1:] or ["--run s3_cosine --loss cosine",
                        "--run s7_ce_224_e80 --loss ce --size 224 --epochs 80"]


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


cells = []
for name in ("openset_eval.py", "scratch_eval.py"):
    body = (ROOT / "src" / name).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile src/{name}\n" + body))
cells.insert(0, code("import os\nos.makedirs('/kaggle/working/src', exist_ok=True)\n%cd /kaggle/working"))
cells.append(code("""import glob, os, subprocess
csv = glob.glob('/kaggle/input/**/train.csv', recursive=True)
print(csv)
src = os.path.dirname(csv[0])
if not os.path.exists('data'):
    os.symlink(src, 'data')
os.makedirs('results', exist_ok=True)
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
"""))
cells.append(code(f"""import subprocess, os, torch
JOBS = {json.dumps(jobs)}
n_gpu = max(torch.cuda.device_count(), 1)
procs = []
for i, args in enumerate(JOBS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % n_gpu))
    log = open(f'results/log_kaggle_job{{i}}.txt', 'w')
    procs.append(subprocess.Popen(['python', 'src/scratch_eval.py'] + args.split(),
                                  stdout=log, stderr=subprocess.STDOUT, env=env))
codes = [p.wait() for p in procs]
print('exit codes', codes)
for i in range(len(JOBS)):
    print(open(f'results/log_kaggle_job{{i}}.txt').read()[-6000:])
"""))
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                  "language": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "kaggle" / "scratch_runs.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(out, "jobs:", jobs)
