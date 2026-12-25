#!/usr/bin/env bash
# Waits for milang to finish, then runs the pre-registered A/B/C pilot (folds 0, 4).
cd "$(dirname "$0")/.."
while [ ! -f trackb/milang_4_42.json ]; do sleep 20; done
echo "milang done $(date +%T)"
for f in 0 4; do for v in A B C; do
  PYTHONHASHSEED=0 python -u trackb/trackb_src.py $v $f 42 || echo "FAIL $v $f"
done; done
echo "pilot done $(date +%T)"
