#!/bin/bash
# v68: lockstep LY kernels (burners in cfg 8, pair vector workers, forced burn in other configs) vs starter
cd "$(dirname "$0")/.."
CXX="g++ -DEVAL -std=c++20 -O2 -pthread -fopenmp $EXTRA"
$CXX -o build/sol68t dag.cpp && $CXX -o build/starter starter-fx.cpp || exit 1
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
  for MZ in "9 8" "9 6 DAG_BURNK=1" "9 3 DAG_BURNK=3" "9 8 DAG_BURN=1 DAG_BURNK=7" "23 12 DAG_PV=8" "23 16 DAG_PV=8 DAG_PS=2" "23 4" "8 8 DAG_BURN=1" "1 12 DAG_BURN=1 DAG_BURNK=2" "5 12 DAG_BURN=1"; do
    set -- $MZ
    got=$(env DAG_MODE=$1 DAG_THREADS=$2 "${@:3}" timeout 20 build/sol68t < $W/in)
    cnt=$((cnt+1))
    if [ "$got" != "$exp" ]; then echo "FAIL seed=$seed MZ=$MZ exp=[$exp] got=[$got]"; fail=$((fail+1)); fi
  done
done
echo "stress68: $cnt runs, $fail failures"
