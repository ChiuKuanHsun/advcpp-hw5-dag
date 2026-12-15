#!/bin/bash
# equal-cost graphs: sol71 (aligned run_xa via wave_sync / batch_sync, every vector count) vs starter
cd "$(dirname "$0")/.."
N=${1:-30}; W=$(mktemp -d); fail=0; runs=0
for s in $(seq 1 $N); do
  python3 stress/eqgen.py $s > $W/in
  exp=$(timeout 60 build/starter < $W/in)
  for E in "DAG_NOLS=1 DAG_WS=1 DAG_XAMIN=1" "DAG_NOLS=1 DAG_WS=1" "DAG_NOLS=1 DAG_NOWS=1 DAG_XAMIN=1" "DAG_XAMIN=1" "DAG_NOLS=1 DAG_WS=1 DAG_XAMIN=1 DAG_THREADS=5" "DAG_NOLS=1 DAG_WS=1 DAG_XAMIN=1 DAG_WSK=19" "DAG_NOLS=1 DAG_WS=1 DAG_XAMIN=1 DAG_WSK=26" "DAG_NOLS=1 DAG_WS=1 DAG_XAMIN=1 DAG_WSK=30" "DAG_NOLS=1 DAG_NOWS=1 DAG_XAMIN=1 DAG_BSK=27" "DAG_NOLS=1 DAG_NOWS=1 DAG_NOBS=1 DAG_CS=1 DAG_XAMIN=1"; do
    got=$(env DAG_THREADS=12 $E timeout 60 build/sol71 < $W/in); runs=$((runs+1))
    [ "$got" = "$exp" ] || { fail=$((fail+1)); echo "FAIL seed $s $E"; }
  done
done
echo "eq71: $runs runs, $fail failures"
