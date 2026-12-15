#!/bin/bash
# usage: dis.sh binary 'kern<VY, 0, 9>'  -> loop body instructions of that function (from first vp* after the loop label)
objdump -d --no-show-raw-insn -C "$1" | awk -v K="$2" 'index($0, "<unsigned long " K "(")>0 && /:$/ {p=1; next} p && /^$/ {exit} p' | cut -f2- | sed 's/  */ /g'
