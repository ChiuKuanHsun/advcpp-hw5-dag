#!/bin/bash
cd "$(dirname "$0")"
g++ -DEVAL -std=c++20 -O2 -pipe -pthread -c -o up58.o up58.cpp
objdump -d --no-show-raw-insn -C up58.o > up58.dis
awk '/<run_m8/,/ret/' up58.dis | head -50
echo ======
awk '/kern<0, 0, 1>/,/ret/' up58.dis | head -70
