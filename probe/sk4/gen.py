# emits lockstep inline-asm kernels: ly<V> (V ymm chains, op j of every chain adjacent) and ls<S> (S scalar chains)
import sys
def vround(V, bname):
    L = []
    L += [f'"vpaddq %[{bname}{j}], %[x{j}], %[x{j}]\\n\\t"' for j in range(V)]
    if bname == 'b': L += [f'"vpaddq %[one], %[b{j}], %[c{j}]\\n\\t"' for j in range(V)]
    else: L += [f'"vpaddq %[two], %[b{j}], %[b{j}]\\n\\t"' for j in range(V)]
    for sh, m in ((30, 'm1'), (27, 'm2'), (31, None)):
        L += [f'"vpsrlq ${sh}, %[x{j}], %[t{j}]\\n\\t"' for j in range(V)]
        L += [f'"vpxor %[t{j}], %[x{j}], %[x{j}]\\n\\t"' for j in range(V)]
        if m: L += [f'"vpmullq %[{m}], %[x{j}], %[x{j}]\\n\\t"' for j in range(V)]
    return L
def ly(V):
    xs = ', '.join(f'x{j} = VY::init(seed * 64 + 8 * {j})' for j in range(V))
    bs = ', '.join(f'b{j} = VY::set1(GOLDEN + 3 * {j})' for j in range(V))
    ts = ', '.join([f't{j}' for j in range(V)] + [f'c{j}' for j in range(V)])
    body = '\n      '.join(vround(V, 'b') + vround(V, 'c'))
    outs = ', '.join([f'[x{j}] "+v"(x{j})' for j in range(V)] + [f'[b{j}] "+v"(b{j})' for j in range(V)] + [f'[t{j}] "=&v"(t{j})' for j in range(V)] + [f'[c{j}] "=&v"(c{j})' for j in range(V)])
    fold = ' + '.join(f'VY::fold(x{j}) * {2 * j + 1}' for j in range(V))
    return f'''TGT __attribute__((noinline)) u64 ly{V}(u64 iters, u64 seed) {{
  __m256i {xs}, {bs}, {ts};
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1), two = VY::set1(2);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      {body}
      : {outs}
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [two] "v"(two));
  return {fold};
}}
'''
def sround(S):
    L = []
    L += [f'"add %[b{i}], %[x{i}]\\n\\t"' for i in range(S)]
    L += [f'"add $1, %[b{i}]\\n\\t"' for i in range(S)]
    for c, m in (('c30', 'm1'), ('c27', 'm2'), ('c31', None)):
        L += [f'"shrx %[{c}], %[x{i}], %[t{i}]\\n\\t"' for i in range(S)]
        L += [f'"xor %[t{i}], %[x{i}]\\n\\t"' for i in range(S)]
        if m: L += [f'"imul %[{m}], %[x{i}]\\n\\t"' for i in range(S)]
    return L
def ls(S):
    xs = ', '.join(f'x{i} = mix(seed * 64 + {i})' for i in range(S))
    bs = ', '.join(f'b{i} = GOLDEN + 5 * {i}' for i in range(S))
    ts = ', '.join(f't{i}' for i in range(S))
    body = '\n      '.join(sround(S) + sround(S))
    outs = ', '.join([f'[x{i}] "+r"(x{i})' for i in range(S)] + [f'[b{i}] "+r"(b{i})' for i in range(S)] + [f'[t{i}] "=&r"(t{i})' for i in range(S)])
    sm = ' + '.join(f'x{i}' for i in range(S))
    return f'''TGT __attribute__((noinline)) u64 ls{S}(u64 iters, u64 seed) {{
  u64 {xs}, {bs}, {ts};
  u64 c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      {body}
      : {outs}
      : [c30] "r"(c30), [c27] "r"(c27), [c31] "r"(c31), [m1] "r"(m1), [m2] "r"(m2) : "cc");
  return {sm};
}}
'''
if __name__ == '__main__':
    out = open(sys.argv[1], 'w')
    for V in (1, 2, 3, 4): out.write(ly(V))
    for S in (1, 2, 3): out.write(ls(S))
