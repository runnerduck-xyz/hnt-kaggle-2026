"""Build kaggle/colab_runs.ipynb from the local src files (exact same code).

Colab setup: mounts Google Drive, unzips MyDrive/hnt-2026-plankton.zip to
/content/data, and points results/ at MyDrive/hnt_results so every finished
split survives a runtime disconnect. Jobs run one after another on the single T4.

Usage: python src/make_colab_nb.py "<args job 1>" ["<args job 2>" ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
jobs = sys.argv[1:] or ["--run s7_ce_224_e80 --loss ce --size 224 --epochs 80"]


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


cells = [code("""from google.colab import drive
drive.mount('/content/drive')
import os, zipfile, subprocess
os.chdir('/content')
os.makedirs('src', exist_ok=True)
ZIP = '/content/drive/MyDrive/hnt-2026-plankton.zip'
if not os.path.exists('data/train.csv'):
    zipfile.ZipFile(ZIP).extractall('data')
OUT = '/content/drive/MyDrive/hnt_results'
os.makedirs(OUT, exist_ok=True)
if not os.path.exists('results'):
    os.symlink(OUT, 'results')
print(len(os.listdir('data/train')), len(os.listdir('data/test')))
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
""")]
for name in ("openset_eval.py", "scratch_eval.py"):
    body = (ROOT / "src" / name).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile src/{name}\n" + body))
cells.append(code(f"""import subprocess
JOBS = {json.dumps(jobs)}
for i, args in enumerate(JOBS):
    log = f'results/log_colab_{{args.split()[1]}}.txt'
    with open(log, 'w') as f:
        p = subprocess.Popen(['python', 'src/scratch_eval.py'] + args.split(),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if 'warn' not in line.lower():
                print(line, end='', flush=True)
            f.write(line); f.flush()
    print('exit code', p.wait())
"""))
nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "kaggle" / "colab_runs.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(out, "jobs:", jobs)
