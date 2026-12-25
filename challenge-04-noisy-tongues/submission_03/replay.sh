#!/usr/bin/env bash
# CUDA replay harness for a candidate bundle (prepared 2026-12-19 ~06:15, not yet run).
# Usage: bash submission_03/replay.sh <bundle_dir> <reference_csv> <out_dir>
# Runs predict.sh on (1) full test.csv, (2) the same ids shuffled (seed 7), (3) a random half
# (seed 42) staged in a separate test directory holding only those files, then compares every
# output to the reference CSV by Id. Prints PASS only if all three match exactly.
set -euo pipefail
BUNDLE="$(cd "$1" && pwd)"; REF="$(realpath "$2")"; OUT="$(mkdir -p "$3" && cd "$3" && pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"
python - "$DATA/test.csv" "$OUT" <<'PY'
import sys, pandas as pd, numpy as np
t = pd.read_csv(sys.argv[1]); out = sys.argv[2]
t.sample(frac=1, random_state=7).to_csv(f'{out}/test_shuffled.csv', index=False)
t.sample(n=len(t) // 2, random_state=42).to_csv(f'{out}/test_half.csv', index=False)
PY
# half set: physically separate directory with only the retained clips
rm -rf "$OUT/half_data"; mkdir -p "$OUT/half_data/test"
python - "$DATA" "$OUT" <<'PY'
import sys, shutil, pandas as pd
from pathlib import Path
data, out = Path(sys.argv[1]), Path(sys.argv[2])
t = pd.read_csv(data / 'test.csv'); h = pd.read_csv(out / 'test_half.csv')
col = 'audio_path' if 'audio_path' in t.columns else None
for _, r in h.iterrows():
    src = data / r[col] if col else next((data / 'test').glob(f"{r['Id']}.*"))
    dst = out / 'half_data' / (r[col] if col else f'test/{src.name}')
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
PY
run() { DATA_DIR="$1" TEST_CSV="$2" WEIGHTS_DIR="$BUNDLE/weights" OUT_CSV="$3" bash "$BUNDLE/predict.sh" > "$3.log" 2>&1; }
run "$DATA" "$DATA/test.csv" "$OUT/full.csv"
run "$DATA" "$OUT/test_shuffled.csv" "$OUT/shuffled.csv"
run "$OUT/half_data" "$OUT/test_half.csv" "$OUT/half.csv"
python - "$REF" "$OUT" <<'PY'
import sys, pandas as pd
ref = pd.read_csv(sys.argv[1]).set_index('Id').sort_index(); out = sys.argv[2]; ok = True
for name in ('full', 'shuffled', 'half'):
    p = pd.read_csv(f'{out}/{name}.csv').set_index('Id').sort_index()
    r = ref.loc[p.index]
    bad = (p != r).any(axis=1).sum()
    print(f'{name}: {len(p)} rows, {bad} mismatches'); ok &= bad == 0 and p.index.is_unique
print('PASS' if ok else 'FAIL')
PY
