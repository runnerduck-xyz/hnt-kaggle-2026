#!/usr/bin/env bash
# Run predict.sh on the full, shuffled and half test lists and compare by id.
# Usage: bash runs/check_submission.sh <run_dir>   (run_dir holds weights/model.safetensors)
set -euo pipefail
RUN="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python - "$RUN" <<'EOF'
import sys, pandas as pd
run = sys.argv[1]
t = pd.read_csv("data/test.csv")
t.sample(frac=1, random_state=7).to_csv(f"{run}/test_shuffled.csv", index=False)
t.sample(frac=0.5, random_state=11).to_csv(f"{run}/test_half.csv", index=False)
EOF
for name in full shuffled half; do
  csv="data/test.csv"
  [ "$name" = shuffled ] && csv="$RUN/test_shuffled.csv"
  [ "$name" = half ] && csv="$RUN/test_half.csv"
  DATA_DIR=data TEST_CSV="$csv" WEIGHTS_DIR="$RUN/weights" OUT_CSV="$RUN/pred_$name.csv" bash bundle/predict.sh
done
python - "$RUN" <<'EOF'
import sys, pandas as pd
run = sys.argv[1]
full = pd.read_csv(f"{run}/pred_full.csv")
sample = pd.read_csv("data/sample_submission.csv")
assert list(full.columns) == list(sample.columns), full.columns
assert full.id.astype(str).tolist() == pd.read_csv("data/test.csv").id.astype(str).tolist()
assert full.label.between(0, 14).all() and full.label.dtype.kind == "i"
f = full.set_index("id").label
for name in ("shuffled", "half"):
    o = pd.read_csv(f"{run}/pred_{name}.csv").set_index("id").label
    req = pd.read_csv(f"{run}/test_{name}.csv").id
    assert sorted(o.index) == sorted(req), name
    print(f"{name}: {(o != f.loc[o.index]).sum()} mismatches of {len(o)}")
print("label counts:", full.label.value_counts().sort_index().to_dict())
print(f"unknown share {(full.label == 14).mean():.3f}; CHECKS PASSED")
EOF
