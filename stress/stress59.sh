#!/bin/bash
# v59 zmm layout: general worker (6 thr configs) with forced kZmm6 table vs starter
cd "$(dirname "$0")/.."
CXX="g++ -DEVAL -std=c++20 -O2 -pthread -fopenmp $EXTRA"
$CXX -o build/sol65 dag.cpp && $CXX -o build/starter starter-fx.cpp || exit 1
W=$(mktemp -d); fail=0; cnt=0
ZA="0:0,1:0,2:0,3:0,4:0,5:0,6:0,7:0,8:0,9:1,10:2,11:3,12:4"; ZC="1:1,2:1,3:1,4:1,5:1,6:1,7:1,8:1,9:1"
ZB="5:1,6:0,7:0,8:0,9:1,10:2"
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
for v in range(n): print(r.getrandbits(63), r.choice([1, 7, 100, 3000, 40000, r.randint(1, 200000)]))
for a, b in sorted(E, key=lambda e: r.random()): print(a, b)
PY
  exp=$(build/starter < $W/in)
  for M in 9 8 14; do
    for Z in "$ZA" "$ZB"; do
      got=$(DAG_MODE=$M DAG_THREADS=6 DAG_ZMM6="$Z" timeout 20 build/sol65 < $W/in)
      cnt=$((cnt+1))
      if [ "$got" != "$exp" ]; then echo "FAIL seed=$seed M=$M Z=$Z exp=[$exp] got=[$got]"; fail=$((fail+1)); fi
    done
  done
done
echo "stress59: $cnt runs, $fail failures"
rm -rf $W
