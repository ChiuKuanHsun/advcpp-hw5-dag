#!/bin/bash
cd "$(dirname "$0")/../.."
for f in ${FILES:-t10s c111 c121 c122 c124}; do
  echo -n "$f: new "; DAG_CFGDBG=1 ./build/sol67 < probe/up76/$f.in 2>&1 >/dev/null | tr '\n' ' '
  echo -n " | old "; DAG_CFGDBG=1 DAG_PAIROLD=1 ./build/sol67 < probe/up76/$f.in 2>&1 >/dev/null
done
