#!/usr/bin/env bash
# Evaluate a checkpoint: dump views v0,v1,v3,v4,v5 on stress dev, dev_hard, clean (or the sealed
# final manifest with SETS=final) and score R1 and R2 rules plus per-line-count deletion rates.
# Usage: tools/eval_ckpt.sh WEIGHTS_DIR TAG [workers]     SETS="stress_dev dev_hard clean" default
set -euo pipefail
w=$1; tag=$2; n=${3:-4}; out=runs/views/$tag; mkdir -p $out
for key in ${SETS:-stress_dev dev_hard clean}; do
  case $key in
    stress_dev) m=data/stress/dev.csv; i=data/stress/dev;;
    dev_hard) m=data/stress/dev_hard.csv; i=data/stress/dev_hard;;
    clean) m=runs/audit/validation_reference.csv; i=data/train/train;;
    final) m=data/stress/final.csv; i=data/stress/final;;
  esac
  [ -f $out/${key}_all.jsonl ] || python tools/views.py --weights $w --manifest $m --images $i \
      --out $out/${key}_all.jsonl --views v0,v1,v3,v4,v5 --workers $n --threads 1 >/dev/null
done
python tools/score_views.py $out $tag ${SETS:-stress_dev dev_hard clean}
