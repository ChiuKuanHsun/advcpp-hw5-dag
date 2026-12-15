#!/bin/bash
# local answers with build/sol71: default + forced aligned / cohort paths with every vector count on run_xa
cd "$(dirname "$0")/.."
ok=0; bad=0
for f in tests/*.in; do
  a=${f%.in}.ans
  for E in "" "DAG_XAMIN=1" "DAG_WS=1 DAG_XAMIN=1" "DAG_NOWS=1 DAG_NOBS=1 DAG_CS=1 DAG_XAMIN=1" "DAG_NOWS=1 DAG_CS=1 DAG_XAMIN=3" "DAG_MODE=1 DAG_XAMIN=1"; do
    r=$(env DAG_THREADS=12 $E timeout 120 build/sol71 < "$f")
    if [ "$r" = "$(cat "$a")" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "BAD $f $E"; fi
  done
done
echo "ans71: ok $ok bad $bad"
