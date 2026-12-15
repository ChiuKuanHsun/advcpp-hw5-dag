#!/bin/bash
# loop.sh BIN PATTERN: the largest backward-jump loop of the function: line count, rsp refs, op mix
cd "$(dirname "$0")"
./fn.sh "$1" "$2" > /tmp/f.dis
python3 - "$2" <<'PY'
import re,sys
L=[l for l in open('/tmp/f.dis') if re.match(r'\s+[0-9a-f]+:',l)]
addr=[int(l.split(':')[0],16) for l in L]
best=None
for i,l in enumerate(L):
    m=re.search(r'\sj\w+\s+([0-9a-f]+)\s',l)
    if m:
        t=int(m.group(1),16)
        if t<addr[i]:
            j=addr.index(t) if t in addr else None
            if j is not None and (best is None or i-j>best[1]-best[0]): best=(j,i)
j,i=best
body=L[j:i+1]
ops={}
for l in body:
    op=l.split('\t')[1].split()[0] if '\t' in l else '?'
    ops[op]=ops.get(op,0)+1
print(sys.argv[1],'loop ops',len(body),'rsp',sum('rsp' in l for l in body),sorted(ops.items(),key=lambda x:-x[1]))
PY
