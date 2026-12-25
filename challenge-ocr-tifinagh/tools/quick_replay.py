"""Fast replay: unzip bundle, copy N random test PNGs to a fresh folder, request them shuffled via predict.sh,
compare to the frozen CSV. Usage: python tools/quick_replay.py BUNDLE.zip FROZEN.csv OUT_DIR [N]"""
import csv, os, random, shutil, subprocess, sys, zipfile, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import read_rows, write_rows
zp, frozen, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 800
if out.exists(): shutil.rmtree(out)
(out / "bundle").mkdir(parents=True); zipfile.ZipFile(zp).extractall(out / "bundle")
ref = read_rows(frozen, require_text=False)
ids = sorted(ref); pick = random.Random(99).sample(ids, n); random.Random(5).shuffle(pick)
src = {p.name: p for p in Path("data/test").rglob("*.png")}
(out / "data" / "test").mkdir(parents=True)
for k in pick: shutil.copy2(src[k], out / "data" / "test" / k)
write_rows(out / "ids.csv", {k: "" for k in pick})
env = dict(os.environ, DATA_DIR=str(out / "data"), TEST_CSV=str(out / "ids.csv"), WEIGHTS_DIR=str(out / "bundle" / "weights"), OUT_CSV=str(out / "pred.csv"))
bash = os.environ.get("REPLAY_BASH", r"C:\Program Files\Git\usr\bin\bash.exe")
subprocess.run([bash, str(out / "bundle" / "predict.sh")], env=env, check=True)
rows = read_rows(out / "pred.csv", require_text=False)
order = [r["image"] for r in csv.DictReader(open(out / "pred.csv", encoding="utf-8"))]
rep = {"rows": len(rows), "order_matches": order == pick, "mismatches": sum(rows[k] != ref[k] for k in rows), "empty": sum(not v for v in rows.values())}
shutil.rmtree(out / "data"); (out / "report.json").write_text(json.dumps(rep) + "\n"); print(json.dumps(rep))
