#!/bin/bash
cd "$(dirname "$0")/.."
g++ -DEVAL -std=c++20 -O2 -pipe -pthread -fopenmp -s submit/v68m.cpp -o build/v68m || exit 1
ok=0; bad=0
for f in tests/*.in; do
  r=$(timeout 120 build/v68m < "$f")
  if [ "$r" = "$(cat "${f%.in}.ans")" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "BAD $f"; fi
done
for f in probe/up76/t10s.in; do echo "t10s $(DAG_CFGDBG=1 build/v68m < $f 2>&1 | tr '\n' ' ')"; done
echo "v68m answers: ok $ok bad $bad"
