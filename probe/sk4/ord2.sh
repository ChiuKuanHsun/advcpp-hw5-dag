#!/bin/bash
# op order of a function whose demangled name contains $2 (first match), hot instructions only
objdump -d --no-show-raw-insn -C "$1" | awk -v K="$2" 'index($0, K)>0 && /^[0-9a-f]+ <.*>:$/ {p=1; next} p && /^$/ {exit} p' | cut -f2- | sed 's/  */ /g' | grep -E '^(vp(addq|srlq|xor|mullq|ternlogq)|j[a-z]+|shrx|imul|xor|add|lea) ' | awk '{n=split($2,a,","); print $1 "/" a[n]}' | sed 's/^vpsrlq/S/;s/^vpxor/X/;s/^vpmullq/M/;s/^vpaddq/A/;s/^vpternlogq/T/;s/%ymm//;s/%zmm/z/;s/^shrx/s/;s/^imul/m/;s/^xor/x/;s/^add/a/;s/^lea/l/' | tr '\n' ' '
echo
