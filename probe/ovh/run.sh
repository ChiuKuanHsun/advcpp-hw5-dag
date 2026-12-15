#!/bin/bash
mkdir -p ~/ovh && cp -u "$(dirname "$0")"/{t3.in,t7.in,tim} ~/ovh/ 2>/dev/null
cd ~/ovh
for f in t3 t7; do for i in 1 2 3; do /usr/bin/time -f 'wall %e' env DAG_TIM=1 $EXTRA ./tim < $f.in 2>&1 >/dev/null | tr '\n' ' '; echo; done; done
