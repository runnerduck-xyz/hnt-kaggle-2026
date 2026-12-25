#!/usr/bin/env bash
# Usage: tools/rbench.sh WEIGHTS_DIR TAG [RECIPE] [sets...]; writes runs/rb/TAG/SET.csv
set -uo pipefail
w=$1; tag=$2; recipe=${3:-R3}; shift 3 || shift $#
sets=${@:-dev_hard dev_faint stress_dev clean}
out=runs/rb/$tag; mkdir -p $out
for s in $sets; do
  case $s in
    dev_hard) m=data/stress/dev_hard.csv; d=data/stress/dev_hard;;
    dev_faint) m=data/stress/dev_faint.csv; d=data/stress/dev_faint;;
    stress_dev) m=data/stress/dev.csv; d=data/stress/dev;;
    clean) m=runs/audit/validation_reference.csv; d=data/train/train;;
  esac
  python infer.py --data $d --test-csv $m --weights $w --output $out/$s.csv --recipe $recipe --workers ${WORKERS:-5} --threads 1
  python tools/pair.py $m runs/line_probe/${s}_r3.csv $out/$s.csv | sed "s/^/$tag $s /" | tee -a $out/pair.txt
done
