"""Check that predictions are per-image: shuffled order and a random half give identical labels."""
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
W = os.path.join(HERE, "bundle", "weights")
T = os.path.join(HERE, "tmp"); os.makedirs(T, exist_ok=True)
ids = pd.read_csv(os.path.join(DATA, "test.csv"))
ids.sample(frac=1, random_state=7).to_csv(os.path.join(T, "test_shuf.csv"), index=False)
ids.sample(frac=0.5, random_state=11).to_csv(os.path.join(T, "test_half.csv"), index=False)


def run(csv, out):
    subprocess.check_call([sys.executable, os.path.join(HERE, "bundle", "src", "predict.py"), "--data_dir", DATA,
                           "--test_csv", csv, "--weights_dir", W, "--out_csv", out])
    return pd.read_csv(out).set_index("id")["label"]


ref = pd.read_csv(os.path.join(HERE, "submission.csv")).set_index("id")["label"]
shuf = run(os.path.join(T, "test_shuf.csv"), os.path.join(T, "pred_shuf.csv"))
half = run(os.path.join(T, "test_half.csv"), os.path.join(T, "pred_half.csv"))
d1 = (shuf.reindex(ref.index) != ref).sum()
d2 = (half != ref.reindex(half.index)).sum()
print(f"shuffled: {len(shuf)} rows, mismatches {d1}; half: {len(half)} rows, mismatches {d2}")
