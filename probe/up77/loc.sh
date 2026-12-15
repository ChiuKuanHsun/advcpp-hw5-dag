#!/bin/bash
cd "$(dirname "$0")/../.."
g++ -DEVAL -std=c++20 -O2 -pipe -pthread -fopenmp -s dag.cpp -o build/sol68c || exit 1
for f in probe/up76/t10s.in probe/up76/c121.in probe/up76/c111.in; do
  for E in "" "DAG_NOLY=1"; do
    s=$(date +%s.%N); r=$(env DAG_THREADS=12 DAG_CFGDBG=1 $E build/sol68c < $f 2>/tmp/err); e=$(date +%s.%N)
    echo "$f [$E] $r $(echo "$e - $s" | bc) $(grep burn /tmp/err)"
  done
done
