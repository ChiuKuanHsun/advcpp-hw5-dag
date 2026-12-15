#!/bin/bash
# usage: ./bench.sh [solution.cpp] [repeats]
# Compiles like the judge (minus -ltbb), generates tests once, checks vs starter, prints times.
set -e
cd "$(dirname "$0")"
SOL=${1:-dag.cpp}
REP=${2:-1}
TD=${TESTDIR:-tests}
CXX="g++ -DEVAL -std=c++20 -O2 -pipe -pthread -fopenmp -s"
mkdir -p $TD build
[ build/gen -nt gen.cpp ] || g++ -O2 -std=c++20 -o build/gen gen.cpp
[ build/starter -nt starter-fx.cpp ] || $CXX -o build/starter starter-fx.cpp
$CXX -o build/sol "$SOL"

# name type n m total
TESTS="
t0_dense   0 200000 2000000 2000000000
t1_deep    1 200000 2000000 2000000000
t2_chain   2 200000 2000000 500000000
t3_layer   3 200000 2000000 2000000000
t4_spine   4 200000 2000000 500000000
t5_star    5 200000 2000000 2000000000
t6_tiny    6 200000 2000000 2000000
t7_huge    7 200000 2000000 2000000000
s_sample   x 0 0 0
"
cp -n sample.in $TD/s_sample.in 2>/dev/null || true
[ -f $TD/s_sample.ans ] || echo "2 14846944583982406294" > $TD/s_sample.ans

total=0; ok=1
while read -r name type n m tc; do
  [ -z "$name" ] && continue
  if [ ! -f $TD/$name.in ]; then
    build/gen $type $n $m $tc 12345 > $TD/$name.in
  fi
  if [ ! -f $TD/$name.ans ]; then
    s=$(date +%s.%N); build/starter < $TD/$name.in > $TD/$name.ans; e=$(date +%s.%N)
    echo "$(echo "$e - $s" | bc)" > $TD/$name.seq
  fi
  for r in $(seq $REP); do
    s=$(date +%s.%N); out=$(timeout 90 build/sol < $TD/$name.in || echo TIMEOUT); e=$(date +%s.%N)
    t=$(echo "$e - $s" | bc)
    if [ "$out" == "$(cat $TD/$name.ans)" ]; then st=OK; else st=WRONG; ok=0; fi
    total=$(echo "$total + $t" | bc)
    printf "%-10s %-5s %7.3fs  (seq %7.3fs)\n" $name $st $t $(cat $TD/$name.seq 2>/dev/null || echo 0)
  done
done <<< "$TESTS"
printf "TOTAL %.3fs  allOK=%d\n" $total $ok
