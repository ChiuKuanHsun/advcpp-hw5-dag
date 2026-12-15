#!/bin/bash
# usage: cmp.sh binA binB [env for B] -- compares answers/time on synthetic inputs
cd "$(dirname "$0")/../.."
A=$1; B=$2; shift 2
for f in ${FILES:-t10s c111 c121 c122 c124}; do
  s=$(date +%s.%N); ra=$($A < probe/up76/$f.in); e=$(date +%s.%N); ta=$(echo "$e - $s" | bc)
  s=$(date +%s.%N); rb=$(env "$@" $B < probe/up76/$f.in); e=$(date +%s.%N); tb=$(echo "$e - $s" | bc)
  ok=OK; [ "$ra" == "$rb" ] || ok=DIFF
  echo "$f $ok A=$ta B=$tb  [$ra]"
done
