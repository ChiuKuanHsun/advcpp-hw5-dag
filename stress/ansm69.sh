#!/bin/bash
cd "$(dirname "$0")/.."
g++ -DEVAL -std=c++20 -O2 -pipe -pthread -fopenmp -s submit/v69m.cpp -o build/v69m || exit 1
ok=0; bad=0
for f in tests/*.in; do
  r=$(timeout 120 build/v69m < "$f")
  if [ "$r" = "$(cat "${f%.in}.ans")" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "BAD $f"; fi
done
for f in probe/up76/t10s.in; do echo "t10s $(DAG_CFGDBG=1 build/v69m < $f 2>&1 | tr '\n' ' ')"; done
echo "v69m answers: ok $ok bad $bad"
