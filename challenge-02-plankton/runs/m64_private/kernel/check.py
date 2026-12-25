"""Private Kaggle CPU replay. No network, training or submission."""
from pathlib import Path
import csv
import hashlib
import os
import subprocess
import tempfile
import zipfile

inputs = Path("/kaggle/input")
archive, = inputs.rglob("m64.zip.bin")
test, = [f for f in inputs.rglob("test.csv") if (f.parent/"test").is_dir()]
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
assert sha == "93d3a7680969b885fb35f1756c8d4d0353b748c709fdac1c554469a05eec1f01"
print("Verified ZIP", sha, flush=True)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", DATA_DIR=str(test.parent),
               TEST_CSV=str(test), WEIGHTS_DIR=str(root/"weights"), OUT_CSV=str(root/"full.csv"))
    subprocess.run(["bash","predict.sh"],cwd=root,env=env,check=True)
    with test.open() as stream:
        ids = [r["id"] for r in csv.DictReader(stream)]
    with (root/"full.csv").open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["id","label"] and len(ids)==len(set(ids))==3000
    assert [k for k,v in rows[1:]] == ids
    assert all(v in {str(i) for i in range(15)} for k,v in rows[1:])
    fingerprint = hashlib.sha256((root/"full.csv").read_text().encode()).hexdigest()
    print("CSV SHA256 LF",fingerprint,flush=True)
    Path("/kaggle/working/fingerprint.txt").write_text(fingerprint)
