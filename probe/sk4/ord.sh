#!/bin/bash
# compact op order of the hot loop: mnemonic+dest register
./dis.sh "$1" "$2" | grep -E '^vp(add|sub|srl|xor|mull|tern)|^j[a-z]+ ' | awk '{n=split($2,a,","); print $1 "/" a[n]}' | sed 's/vpsrlq/S/;s/vpxor/X/;s/vpmullq/M/;s/vpaddq/A/;s/vpternlogq/T/;s/%ymm//;s/%zmm/z/' | tr '\n' ' '
echo
