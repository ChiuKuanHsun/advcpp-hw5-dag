#!/bin/bash
# v61 wide pairs: out-forests (random parent), width 40-64, cost >= 2^16, auto selection vs starter
cd "$(dirname "$0")/.."
W=$(mktemp -d); fail=0; cnt=0; pick=0
for seed in $(seq 1 ${1:-20}); do
  python3 - $seed > $W/in <<'PY'
import random, sys
seed = int(sys.argv[1]); r = random.Random(seed)
Wd = r.randint(38, 64); L = r.randint(8, 40); n = Wd * L
E = []
for l in range(1, L):
    for i in range(Wd):
        if r.random() < 0.97: E.append((l - 1) * Wd + r.randrange(Wd) + 1)
        else: E.append(None)
S = int(__import__("os").environ.get("SC", "0")); lc = [r.choice([1 << 16, 1 << 17, 3 << 16, r.randint(1 << 16, 1 << 18)]) << S for _ in range(L)]
edges = []
k = 0
for l in range(1, L):
    for i in range(Wd):
        a = E[k]; k += 1
        if a is not None: edges.append((a, l * Wd + i + 1))
r.shuffle(edges)
print(n, len(edges))
for v in range(n): print(r.getrandbits(63), lc[v // Wd] + (r.randint(0, 3) if seed % 2 else 0))
for a, b in edges: print(a, b)
PY
  exp=$(build/starter < $W/in)
  for Z in "" 12 7; do
    got=$(DAG_THREADS=$Z timeout 30 build/v61m < $W/in)
    cnt=$((cnt+1))
    if [ "$got" != "$exp" ]; then echo "FAIL seed=$seed T=$Z exp=[$exp] got=[$got]"; fail=$((fail+1)); fi
  done
done
echo "stress61w: $cnt runs, $fail failures"
