#!/bin/bash
cd "$(dirname "$0")"
for f in 'k_al<3, 8, 4>' 'k_alz<3, 4, 4>' 'k_alz<5, 4, 4>' 'k_alz<6, 4, 4>' 'k_alz<7, 4, 4>' 'k_alz<6, 5, 4>'; do ./loop.sh kb5 "$f"; done
