# eqgen.py SEED: random DAG with equal costs (layered or random window) for wave_sync / batch_sync / run_xa tests
import random, sys
r = random.Random(int(sys.argv[1]))
kind = r.randrange(3)
C = r.choice([2048, 3001, 4096, 5000, 7777])
if kind == 0:
    L, W = r.randrange(3, 30), r.randrange(20, 400)
    n = L * W; E = set()
    for l in range(L - 1):
        for i in range(W):
            for _ in range(r.randrange(0, 5)): E.add((l * W + i, (l + 1) * W + r.randrange(W)))
elif kind == 1:
    n = r.randrange(50, 6000); E = set()
    for v in range(n):
        for _ in range(r.randrange(0, 4)):
            w = v + 1 + r.randrange(200)
            if w < n: E.add((v, w))
else:
    n = r.randrange(1, 3000); E = set()
    for _ in range(r.randrange(0, 3 * n + 1)):
        a, b = r.randrange(n), r.randrange(n)
        if a < b: E.add((a, b))
out = [f'{n} {len(E)}']
out += [f'{r.getrandbits(63)} {C}' for _ in range(n)]
out += [f'{a + 1} {b + 1}' for a, b in sorted(E)]
sys.stdout.write('\n'.join(out) + '\n')
