#!/usr/bin/env bash
# Usage: tools/sweep_rescue.sh NAME 'JSON_CFG' [manifest_key]   (manifest_key: stress_dev | clean)
set -euo pipefail
name=$1; cfg=$2; key=${3:-stress_dev}
if [ "$key" = clean ]; then
  man=runs/audit/validation_reference.csv; img=data/train/train; extra="--profiles runs/audit/validation_profiles.json"
else
  man=data/stress/dev.csv; img=data/stress/dev; extra=""
fi
out=runs/bench/rescue_$name/$key
mkdir -p "$out"; echo "$cfg" > "$out/cfg.json"
RESCUE_CFG="$cfg" python tools/bench.py --impl rescue --weights runs/control_e3 --manifest $man \
  --images $img --out "$out" --workers 5 --threads 2 $extra > "$out/stdout.json"
python - "$out" "$name" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]+'/summary.json',encoding='utf-8'))
print(f"{sys.argv[2]:<18} all={s['all']['score']:.4f} cer={s['all']['cer']:.4f} wer={s['all']['wer']:.4f} empty={s['all']['empty']}",
      ' '.join(f"{k.split(':')[-1]}={v['score']:.3f}" for k,v in s.items() if k.startswith(('recipe','contrast','clean')) and 'score' in v))
PY
