#!/bin/bash
# fn.sh BIN PATTERN: print the disassembly of functions whose symbol matches PATTERN (grep -E)
objdump -d --no-show-raw-insn -C "$1" | awk -v pat="$2" '/^[0-9a-f]+ <.*>:$/{p = ($0 ~ pat)} p'
