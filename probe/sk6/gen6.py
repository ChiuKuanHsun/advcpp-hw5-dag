# sk6: explicit-register full-asm lockstep kernels X<S,V> (no 30-operand limit). ctx layout (u64):
# [0,4V) x  [4V,8V) b  [8V,8V+S) sx  [8V+S,8V+2S) sb  then C1, C2, 1
import sys
def kern(name, S, V, order, shrx):
    ev = V > 4
    yx = lambda j: f'%%ymm{j}'
    yb = lambda j: f'%%ymm{V + j}'
    yt = lambda j: f'%%ymm{2 * V + j}'
    M1, M2, ONE = f'%%ymm{3 * V}', f'%%ymm{3 * V + 1}', f'%%ymm{3 * V + 2}'
    XOR = 'vpxorq' if ev else 'vpxor'
    if S <= 2 and shrx:
        SX = ['%%r8', '%%r9']; SB = ['%%r10', '%%r11']; ST = ['%%rax', '%%rdx']; SM1, SM2 = '%%r12', '%%r13'
        CS = {30: '%%r14', 27: '%%r15', 31: '%%rsi'}
    else:
        SX = ['%%r8', '%%r9', '%%r10']; SB = ['%%r11', '%%r12', '%%r13']; ST = ['%%rax', '%%rdx', '%%rsi']; SM1, SM2 = '%%r14', '%%r15'
        CS = None
    def vop(op, j):
        if op == 'A': return f'vpaddq {yb(j)}, {yx(j)}, {yx(j)}'
        if op == 'I': return f'vpaddq {ONE}, {yb(j)}, {yb(j)}'
        if op[0] == 'S': return f'vpsrlq ${op[1:]}, {yx(j)}, {yt(j)}'
        if op == 'X': return f'{XOR} {yt(j)}, {yx(j)}, {yx(j)}'
        if op == 'M1': return f'vpmullq {M1}, {yx(j)}, {yx(j)}'
        if op == 'M2': return f'vpmullq {M2}, {yx(j)}, {yx(j)}'
    def sop(op, i):
        if op == 'A': return [f'add {SB[i]}, {SX[i]}']
        if op == 'I': return [f'add $1, {SB[i]}']
        if op[0] == 'S':
            k = int(op[1:])
            return [f'shrx {CS[k]}, {SX[i]}, {ST[i]}'] if CS else [f'mov {SX[i]}, {ST[i]}', f'shr ${k}, {ST[i]}']
        if op == 'X': return [f'xor {ST[i]}, {SX[i]}']
        if op == 'M1': return [f'imul {SM1}, {SX[i]}']
        if op == 'M2': return [f'imul {SM2}, {SX[i]}']
    OPS = ['A', 'I', 'S30', 'X', 'M1', 'S27', 'X', 'M2', 'S31', 'X']
    rnd = []
    if order == 0:   # per op: all vectors, then all scalars
        for op in OPS: rnd += [vop(op, j) for j in range(V)] + sum([sop(op, i) for i in range(S)], [])
    elif order == 1: # whole vector round (lockstep), then whole scalar round (lockstep)
        for op in OPS: rnd += [vop(op, j) for j in range(V)]
        for op in OPS: rnd += sum([sop(op, i) for i in range(S)], [])
    elif order == 2: # per op: scalars first
        for op in OPS: rnd += sum([sop(op, i) for i in range(S)], []) + [vop(op, j) for j in range(V)]
    o = 8 * V
    pro = [f'vmovdqu {32 * j}(%%rdi), {yx(j)}' for j in range(V)] + [f'vmovdqu {32 * (V + j)}(%%rdi), {yb(j)}' for j in range(V)]
    pro += [f'mov {8 * (o + i)}(%%rdi), {SX[i]}' for i in range(S)] + [f'mov {8 * (o + S + i)}(%%rdi), {SB[i]}' for i in range(S)]
    c0 = 8 * (o + 2 * S)
    pro += [f'vpbroadcastq {c0}(%%rdi), {M1}', f'vpbroadcastq {c0 + 8}(%%rdi), {M2}', f'vpbroadcastq {c0 + 16}(%%rdi), {ONE}']
    pro += [f'mov {c0}(%%rdi), {SM1}', f'mov {c0 + 8}(%%rdi), {SM2}']
    if CS: pro += [f'mov ${k}, {r}' for k, r in CS.items()]
    epi = [f'vmovdqu {yx(j)}, {32 * j}(%%rdi)' for j in range(V)] + [f'mov {SX[i]}, {8 * (o + i)}(%%rdi)' for i in range(S)]
    epi += ['vzeroupper']
    regs = set(r[2:] for r in SX[:S] + SB[:S] + ST[:S] + [SM1, SM2] + (list(CS.values()) if CS else []))
    clob = ', '.join(f'"{r}"' for r in sorted(regs)) + ', ' + ', '.join(f'"xmm{k}"' for k in range(3 * V + 3))
    J = lambda ls: '"' + ''.join(l + '\\n\\t' for l in ls) + '"'
    body = '      ' + J(pro) + ' "1:\\n\\t" R_' + name + ' R_' + name + ' "dec %%rcx\\n\\tjnz 1b\\n\\t" ' + J(epi)
    mac = '#define R_' + name + ' ' + J(rnd) + '\n'
    return mac + f'''TGT __attribute__((noinline)) u64 {name}(u64 iters, u64 seed) {{
  alignas(32) u64 c[8 * {V} + 2 * {S} + 3];
  for (int j = 0; j < {V}; ++j) {{ _mm256_store_si256((__m256i *)(c + 4 * j), VY::init(seed * 64 + 8 * j)); _mm256_store_si256((__m256i *)(c + 4 * {V} + 4 * j), VY::set1(GOLDEN + 3 * j)); }}
  for (int i = 0; i < {S}; ++i) {{ c[8 * {V} + i] = mix(seed * 64 + 100 + i); c[8 * {V} + {S} + i] = GOLDEN + 5 * i; }}
  c[8 * {V} + 2 * {S}] = C1; c[8 * {V} + 2 * {S} + 1] = C2; c[8 * {V} + 2 * {S} + 2] = 1;
  u64 n = iters; u64 *p = c;
  asm volatile(
{body}
      : "+c"(n) : "D"(p) : "memory", "cc", {clob});
  u64 r = 0;
  for (int j = 0; j < {V}; ++j) r += VY::fold(_mm256_load_si256((const __m256i *)(c + 4 * j))) * (2 * j + 1);
  for (int i = 0; i < {S}; ++i) r += c[8 * {V} + i] * (7 + 2 * i);
  return r;
}}
'''
K = [('x24o0', 2, 4, 0, 1), ('x24o1', 2, 4, 1, 1), ('x24o2', 2, 4, 2, 1), ('x24m', 2, 4, 0, 0),
     ('x36o0', 3, 6, 0, 0), ('x36o1', 3, 6, 1, 0), ('x26o0', 2, 6, 0, 1), ('x22o0', 2, 2, 0, 1), ('x25o0', 2, 5, 0, 1)]
open(sys.argv[1], 'w', newline='\n').write(''.join(kern(*k) for k in K))
