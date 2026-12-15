#!/bin/bash
# v62 wave_sync with futex barrier + steal withdrawal (tiny timeouts force the withdraw path) vs starter
cd "$(dirname "$0")/.."
CXX="g++ -DEVAL -std=c++20 -O2 -pthread -fopenmp $EXTRA"
$CXX -o build/sol62 dag.cpp || exit 1
W=$(mktemp -d); fail=0; cnt=0
for seed in $(seq 1 ${1:-30}); do
  python3 - $seed > $W/in <<'PY'
import random, sys
seed = int(sys.argv[1]); r = random.Random(seed)
L = r.randint(2, 30); Wd = r.randint(1, 300); n = L * Wd
C = r.choice([1, 50, 3000, 40000, 200000])
E = set()
for l in range(L - 1):
    for i in range(Wd):
        for _ in range(r.randint(0, 4)):
            a = l * Wd + i + 1
            b = (min(L - 1, l + 1 + (r.random() < 0.2) * r.randint(0, 3))) * Wd + r.randrange(Wd) + 1
            if b > a: E.add((a, b))
print(n, len(E))
for v in range(n): print(r.getrandbits(63), C)
for a, b in sorted(E, key=lambda e: r.random()): print(a, b)
PY
  exp=$(build/starter < $W/in)
  for S in "DAG_WSSTEALTO=0" "DAG_WSSTEALTO=0.001" "DAG_WSSTEALTO=0.02" "DAG_WSNOPIN=1 DAG_WSSLEEP=0.01 DAG_WSSTEALTO=0.001" "DAG_WSNORESCUE=1 DAG_WSSTEALTO=0"; do
    for Z in 3 12 16; do
      got=$(env DAG_WS=1 DAG_WSQ=64 $S DAG_THREADS=$Z timeout 20 build/sol62 < $W/in)
      cnt=$((cnt+1))
      if [ "$got" != "$exp" ]; then echo "FAIL seed=$seed S=$S Z=$Z exp=[$exp] got=[$got]"; fail=$((fail+1)); fi
    done
  done
done
echo "stress63: $cnt runs, $fail failures"
