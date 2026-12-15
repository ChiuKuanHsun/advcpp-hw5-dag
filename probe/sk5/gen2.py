# lockstep mixed kernels lsy_S_V: per op step, all V ymm ops then all S scalar ops (scalar shift = mov + shr)
import sys
COMBOS = [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (2, 3), (0, 4), (1, 4)]
def rnd(S, V, first):
    L = []
    L += [f'"vpaddq %[b{j}], %[x{j}], %[x{j}]\\n\\t"' for j in range(V)]
    L += [f'"add %[sb{i}], %[sx{i}]\\n\\t"' for i in range(S)]
    L += [f'"vpaddq %[one], %[b{j}], %[b{j}]\\n\\t"' for j in range(V)]
    L += [f'"add $1, %[sb{i}]\\n\\t"' for i in range(S)]
    for sh, m in ((30, 'm1'), (27, 'm2'), (31, None)):
        L += [f'"vpsrlq ${sh}, %[x{j}], %[t{j}]\\n\\t"' for j in range(V)]
        L += [f'"mov %[sx{i}], %[st{i}]\\n\\t" "shr ${sh}, %[st{i}]\\n\\t"' for i in range(S)]
        L += [f'"vpxor %[t{j}], %[x{j}], %[x{j}]\\n\\t"' for j in range(V)]
        L += [f'"xor %[st{i}], %[sx{i}]\\n\\t"' for i in range(S)]
        if m:
            L += [f'"vpmullq %[{m}], %[x{j}], %[x{j}]\\n\\t"' for j in range(V)]
            L += [f'"imul %[s{m}], %[sx{i}]\\n\\t"' for i in range(S)]
    return L
def lsy(S, V):
    vx = ', '.join([f'x{j} = VY::init(seed * 64 + 8 * {j})' for j in range(V)] + [f'b{j} = VY::set1(GOLDEN + 3 * {j})' for j in range(V)] + [f't{j}' for j in range(V)])
    sx = ', '.join([f'sx{i} = mix(seed * 64 + 100 + {i})' for i in range(S)] + [f'sb{i} = GOLDEN + 5 * {i}' for i in range(S)] + [f'st{i}' for i in range(S)] + ['sm1 = C1', 'sm2 = C2'])
    body = '\n      '.join(rnd(S, V, True) + rnd(S, V, False))
    outs = ', '.join([f'[x{j}] "+v"(x{j})' for j in range(V)] + [f'[b{j}] "+v"(b{j})' for j in range(V)] + [f'[t{j}] "=&v"(t{j})' for j in range(V)]
                     + [f'[sx{i}] "+r"(sx{i})' for i in range(S)] + [f'[sb{i}] "+r"(sb{i})' for i in range(S)] + [f'[st{i}] "=&r"(st{i})' for i in range(S)])
    ret = ' + '.join([f'VY::fold(x{j}) * {2 * j + 1}' for j in range(V)] + [f'sx{i} * {7 + 2 * i}' for i in range(S)])
    return f'''TGT __attribute__((noinline)) u64 lsy_{S}_{V}(u64 iters, u64 seed) {{
  __m256i {vx};
  u64 {sx};
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      {body}
      : {outs}
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return {ret};
}}
'''
if __name__ == '__main__':
    out = open(sys.argv[1], 'w', newline='\n')
    for S, V in COMBOS: out.write(lsy(S, V))
