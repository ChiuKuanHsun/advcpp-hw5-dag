#!/bin/bash
# 13 local answers with build/sol68 (default + forced modes)
cd "$(dirname "$0")/.."
for f in tests/*.in; do
  a=${f%.in}.ans
  for E in "" "DAG_MODE=9" "DAG_MODE=23" "DAG_BURN=1"; do
    r=$(env DAG_THREADS=12 $E timeout 120 build/sol68 < "$f")
    if [ "$r" = "$(cat "$a")" ]; then echo "OK $f $E"; else echo "BAD $f $E"; fi
  done
done
