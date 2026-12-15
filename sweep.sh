#!/bin/bash
# usage: sweep.sh src.cpp "DEFINES" tests...   -> prints time per test (best of 2)
cd "$(dirname "$0")"
SRC=$1; DEF=$2; shift 2
g++ -DEVAL -std=c++20 -O2 -pipe -pthread -fopenmp -s $DEF -o build/sweep "$SRC" || exit 1
line="$DEF:"
for f in "$@"; do
  best=999
  for r in 1 2; do
    s=$(date +%s.%N); out=$(DAG_THREADS=${T:-12} timeout 90 build/sweep < tests/$f.in); e=$(date +%s.%N)
    t=$(echo "$e - $s" | bc); [ "$out" == "$(cat tests/$f.ans)" ] || t="WRONG"
    [ "$t" == WRONG ] && { best=WRONG; break; }
    best=$(echo "if ($t < $best) $t else $best" | bc)
  done
  line="$line $f=$best"
done
echo "$line"
