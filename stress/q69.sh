#!/bin/bash
cd "$(dirname "$0")/.."
for f in tests/t7_huge.in tests/t3_layer.in tests/t0_dense.in probe/up76/t10s.in probe/up76/c121.in; do
  r=$(DAG_CFGDBG=1 build/sol70 < "$f" 2>/tmp/e69)
  a=""; [ -f "${f%.in}.ans" ] && { [ "$r" = "$(cat "${f%.in}.ans")" ] && a=OK || a=BAD; }
  echo "$f $a $r | $(tr '\n' ' ' < /tmp/e69)"
done
