#!/usr/bin/env bash
# Matched split bench: v1 recipe vs v11 (per-image median subtraction). Same seed, splits, size, epochs, scoring.
# Waits for the laptop seed-1 baseline (run_final.sh, PID given as $1) to exit first: one GPU job at a time.
cd "$(dirname "$0")/.."
PY=/c/Users/iiiss/anaconda3/envs/lawly/python.exe
while tasklist //FI "PID eq $1" | grep -q "$1"; do sleep 30; done
echo "start $(date '+%F %T')"
$PY src/scratch_eval.py --run b_v1r224 --loss ce --oe 0.5 --epochs 80 --size 224 --seed 0 > results/log_b_v1r224.txt 2>&1; echo "v1 arm exit $? $(date '+%F %T')"
$PY src/scratch_eval.py --run b_v11bg224 --loss ce --oe 0.5 --epochs 80 --size 224 --seed 0 --bgsub > results/log_b_v11bg224.txt 2>&1; echo "v11 arm exit $? $(date '+%F %T')"
