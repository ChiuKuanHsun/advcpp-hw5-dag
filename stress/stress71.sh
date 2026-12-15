#!/bin/bash
# v69: lockstep kernels incl. 12-thread general workers vs starter
cd "$(dirname "$0")/.."
CXX="g++ -DEVAL -std=c++20 -O2 -pthread -fopenmp $EXTRA"
$CXX -o build/sol71t dag.cpp && $CXX -o build/starter starter-fx.cpp || exit 1
W=$(mktemp -d); fail=0; cnt=0
for seed in $(seq 1 ${1:-40}); do
  python3 - $seed > $W/in <<'PY'
import random, sys
seed = int(sys.argv[1]); r = random.Random(seed)
n = r.choice([1, 2, 5, 40, 300, 2000, 5000])
shape = seed % 3
E = set()
if n > 1:
    m = r.randint(0, min(3 * n, n * (n - 1) // 2))
    for _ in range(m):
        if shape == 0:
            a = r.randint(1, n - 1); b = r.randint(a + 1, n)
        elif shape == 1:
            a = r.randint(1, n - 1); b = min(n, a + r.randint(1, 30))
        else:
            W = max(1, n // 20); a = r.randint(1, n - 1); b = min(n, (a // W + 1) * W + r.randint(1, W))
            if b <= a: b = a + 1
        if b <= n: E.add((a, b))
print(n, len(E))
for v in range(n): print(r.getrandbits(63), r.choice([1, 2, 3, 7, 100, 3000, 40000, r.randint(1, 200000)]))
for a, b in sorted(E, key=lambda e: r.random()): print(a, b)
PY
  exp=$(build/starter < $W/in)
  for MZ in "1 12" "1 12 DAG_XAMIN=1" "1 16" "4 12 DAG_XAMIN=1" "19 12" "9 6" "8 8 DAG_BURN=1" "23 12 DAG_PV=8" "1 12 DAG_NOLS=1 DAG_CS=1 DAG_XAMIN=1" "0 12 DAG_NOLS=1 DAG_NOWS=1 DAG_CS=1 DAG_XAMIN=2"; do
    set -- $MZ
    got=$(env DAG_MODE=$1 DAG_THREADS=$2 "${@:3}" timeout 20 build/sol71t < $W/in)
    cnt=$((cnt+1))
    if [ "$got" != "$exp" ]; then echo "FAIL seed=$seed MZ=$MZ exp=[$exp] got=[$got]"; fail=$((fail+1)); fi
  done
done
echo "stress71: $cnt runs, $fail failures"
