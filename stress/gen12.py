# gen12.py KIND: 121/122 = 12-like (256 layers x 64, per-layer lognormal cost, total 2^33), 14 = 256 x 32 chains equal cost (2^34)
import random, sys, math
k = int(sys.argv[1]); r = random.Random(4242)
if k in (121, 122):
    L, W, total = 256, 64, 2**33
    E = [(l * W + (i if k == 121 else r.randrange(W)), (l + 1) * W + i) for l in range(L - 1) for i in range(W)]
    lc = [math.exp(r.gauss(0, 1)) for _ in range(L)]; c = [lc[v // W] for v in range(L * W)]
else:
    L, W, total = 256, 32, 2**34
    E = [(l * W + i, (l + 1) * W + i) for l in range(L - 1) for i in range(W)]; c = [1.0] * (L * W)
n = L * W; f = total / sum(c); E.sort()
out = [f'{n} {len(E)}'] + [f'{r.getrandbits(63)} {max(1, int(x * f))}' for x in c] + [f'{a + 1} {b + 1}' for a, b in E]
sys.stdout.write('\n'.join(out) + '\n')
