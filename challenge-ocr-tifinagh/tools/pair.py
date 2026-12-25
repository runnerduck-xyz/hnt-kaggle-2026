"""Paired comparison of two prediction CSVs against a reference (bootstrap 95% CI on the mean delta).
Usage: python tools/pair.py REF.csv BASE.csv CAND.csv [--fill]"""
import random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import image_score, read_rows
ref = read_rows(Path(sys.argv[1]))
a = read_rows(Path(sys.argv[2]), require_text=False)
b = read_rows(Path(sys.argv[3]), require_text=False)
ids = sorted(ref)
sa = [image_score(ref[i], a.get(i, ""))[0] for i in ids]
sb = [image_score(ref[i], b.get(i, ""))[0] for i in ids]
d = [y - x for x, y in zip(sa, sb)]
rng = random.Random(0)
boots = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(1000))
print(f"n={len(ids)} base={st.mean(sa):.4f} cand={st.mean(sb):.4f} delta={st.mean(d):+.4f} "
      f"ci=[{boots[25]:+.4f},{boots[975]:+.4f}] better={sum(x<0 for x in d)} worse={sum(x>0 for x in d)}")
