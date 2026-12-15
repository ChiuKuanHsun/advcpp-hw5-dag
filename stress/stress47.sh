#!/bin/bash
# random small/medium graphs: compare dag.cpp against starter for many seeds and thread counts
cd "$(dirname "$0")/.."
CXX="g++ -DEVAL -std=c++20 -O2 -pthread -fopenmp $EXTRA"
$CXX -o build/sol47 v47.cpp && $CXX -o build/starter starter-fx.cpp || exit 1
W=$(mktemp -d); fail=0; cnt=0
for seed in $(seq 1 ${1:-200}); do
  type=$((seed % 8)); n=$(( (seed * 7919) % 3000 + 1 )); m=$(( (seed * 104729) % (n * 4 + 1) ))
  [ $n -lt 2 ] && m=0
  maxm=$(( n * (n - 1) / 2 )); [ $m -gt $maxm ] && m=$maxm
  [ $type -eq 3 ] && [ $n -lt 100 ] && type=0
  [ $type -eq 1 ] && [ $n -lt 2000 ] && type=0
  [ $type -eq 4 ] && [ $n -lt 2000 ] && type=0
  tc=$(( (seed % 3 == 0) ? 0 : (seed % 3 == 1 ? n * 300 : n * 5000) ))
  timeout 3 build/gen $type $n $m $tc $seed > $W/in 2>/dev/null || continue
  exp=$(build/starter < $W/in)
  for T in 1 3 12 32; do
    got=$(DAG_MODE=$MODE DAG_LW=$LWN DAG_LW1=$LW1 DAG_THREADS=$T timeout 20 build/sol47 < $W/in)
    cnt=$((cnt+1))
    if [ "$got" != "$exp" ]; then echo "FAIL seed=$seed type=$type n=$n m=$m T=$T exp=[$exp] got=[$got]"; fail=$((fail+1)); fi
  done
done
echo "stress: $cnt runs, $fail failures"
rm -rf $W
