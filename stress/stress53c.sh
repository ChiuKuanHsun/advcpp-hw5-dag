#!/bin/bash
# equal-cost graphs: batch_sync (forced) vs starter, various shapes / thread counts / batch sizes
cd "$(dirname "$0")/.."
CXX="g++ -DEVAL -std=c++20 -O2 -pthread -fopenmp $EXTRA"
$CXX -o build/sol53 v53.cpp && $CXX -o build/starter starter-fx.cpp || exit 1
W=$(mktemp -d); fail=0; cnt=0
for seed in $(seq 1 ${1:-60}); do
  python3 - $seed > $W/in <<'PY'
import random, sys
seed = int(sys.argv[1]); r = random.Random(seed)
n = r.choice([1, 2, 5, 40, 300, 2000, 5000])
C = r.choice([2048, 2049, 3000, 4099])
shape = seed % 3
E = set()
if n > 1:
    m = r.randint(0, min(4 * n, n * (n - 1) // 2))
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
for v in range(n): print(r.getrandbits(63), C)
for a, b in sorted(E, key=lambda e: r.random()): print(a, b)
PY
  exp=$(build/starter < $W/in)
  for T in 1 2 5 12 16; do
    for K in 35 7; do
      got=$(DAG_SL=1 DAG_SLV=$((K/5+1)) DAG_SLCHUNK=$((K*9)) DAG_THREADS=$T timeout 20 build/sol53 < $W/in)
      cnt=$((cnt+1))
      if [ "$got" != "$exp" ]; then echo "FAIL seed=$seed T=$T K=$K exp=[$exp] got=[$got]"; fail=$((fail+1)); fi
    done
  done
done
echo "stress52: $cnt runs, $fail failures"
rm -rf $W
