#!/usr/bin/env bash
# Single-view rescue config on stress dev, hard dev and clean. Usage: tools/tri_bench.sh NAME 'JSON'
set -euo pipefail
name=$1; cfg=$2; out=runs/bench/rescue_$name; mkdir -p $out; echo "$cfg" > $out/cfg.json
run(){ RESCUE_CFG="$cfg" python tools/bench.py --impl rescue --weights runs/control_e3 --manifest $1 --images $2 --out $out/$3 --workers 4 --threads 1 > /dev/null; }
run data/stress/dev.csv data/stress/dev stress_dev
run data/stress/dev_hard.csv data/stress/dev_hard dev_hard
run runs/audit/validation_reference.csv data/train/train clean
python - $out $name <<'PY'
import json,sys
g=lambda k: json.load(open(f"{sys.argv[1]}/{k}/summary.json",encoding='utf-8'))['all']
print(f"{sys.argv[2]:<22}", '  '.join(f"{k}={g(k)['score']:.4f}/e{g(k)['empty']}" for k in ('stress_dev','dev_hard','clean')))
PY
