#!/bin/bash
cd "$(dirname "$0")"
B=$1; shift
for f in "$@"; do echo "== $f"; ./ord2.sh "$B" "$f" | cut -c1-1400; done
