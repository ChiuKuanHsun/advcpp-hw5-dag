# kb5: explicit-register aligned kernels: S scalar lanes (shared round B) + Z zmm (or Y ymm) vectors, 2 rounds / iteration.
# ctx (u64): [0, W*NV) vector x | [W*NV, +S) scalar x | B | C1 | C2 | 1
import sys
GS = ['r8', 'r9', 'r10', 'r11', 'r12', 'r13', 'r14']
def kern(name, S, NV, zmm, inter=True):
    W = 8 if zmm else 4
    R = 'zmm' if zmm else 'ymm'
    x = lambda j: f'%%{R}{j}'; t = lambda j: f'%%{R}{NV + j}'
    VB, M1, M2, ONE = f'%%{R}{2 * NV}', f'%%{R}{2 * NV + 1}', f'%%{R}{2 * NV + 2}', f'%%{R}{2 * NV + 3}'
    o = W * NV
    cB, cM1, cM2, c1 = 8 * (o + S), 8 * (o + S + 1), 8 * (o + S + 2), 8 * (o + S + 3)
    vops = [f'vpaddq {VB}, {x(j)}, {x(j)}' for j in range(NV)] + [f'vpaddq {ONE}, {VB}, {VB}']
    for k, m in ((30, M1), (27, M2), (31, None)):
        vops += [f'vpsrlq ${k}, {x(j)}, {t(j)}' for j in range(NV)] + [f'vpxorq {t(j)}, {x(j)}, {x(j)}' for j in range(NV)]
        if m: vops += [f'vpmullq {m}, {x(j)}, {x(j)}' for j in range(NV)]
    sops = []
    TMP = ['rax', 'r11', 'r12', 'r13'] if inter == 'o0' else ['rax'] * 8
    for i in range(S):
        r = '%%' + GS[i]
        tr = '%%' + TMP[i]
        sops += [f'add %%rdx, {r}']
        for k, mo in ((30, cM1), (27, cM2), (31, None)):
            c = {30: '%%rsi', 27: '%%rbx', 31: '%%r15'}[k]
            sops += [f'shrx {c}, {r}, {tr}', f'xor {tr}, {r}']
            if mo: sops += [f'imul {mo}(%%rdi), {r}']
    sops += ['add $1, %%rdx']
    if inter == 'o0':
        rnd = []
        vg = [vops[:NV + 1]] + [vops[NV + 1 + k * NV:NV + 1 + (k + 1) * NV] for k in range(8)]
        per = [sops[i * 9:(i + 1) * 9] for i in range(S)]
        sg = [[p[0] for p in per] + ['add $1, %%rdx']] + [[p[k] for p in per] for k in range(1, 9)]
        for a, b in zip(vg, sg): rnd += a + b
    elif inter:  # merge proportionally
        rnd, a, b = [], 0, 0
        while a < len(vops) or b < len(sops):
            if b >= len(sops) or (a < len(vops) and a * len(sops) <= b * len(vops)): rnd.append(vops[a]); a += 1
            else: rnd.append(sops[b]); b += 1
    else: rnd = vops + sops
    mv = 'vmovdqu64' if zmm else 'vmovdqu'
    pro = [f'{mv} {W * 8 * j}(%%rdi), {x(j)}' for j in range(NV)] + [f'mov {8 * (o + i)}(%%rdi), %%{GS[i]}' for i in range(S)]
    pro += [f'vpbroadcastq {cB}(%%rdi), {VB}', f'vpbroadcastq {cM1}(%%rdi), {M1}', f'vpbroadcastq {cM2}(%%rdi), {M2}', f'vpbroadcastq {c1}(%%rdi), {ONE}']
    pro += [f'mov {cB}(%%rdi), %%rdx', 'mov $30, %%rsi', 'mov $27, %%rbx', 'mov $31, %%r15']
    epi = [f'{mv} {x(j)}, {W * 8 * j}(%%rdi)' for j in range(NV)] + [f'mov %%{GS[i]}, {8 * (o + i)}(%%rdi)' for i in range(S)] + ['vzeroupper']
    J = lambda ls: '"' + ''.join(l + '\\n\\t' for l in ls) + '"'
    clob = ', '.join(f'"{r}"' for r in sorted(set(['rax', 'rbx', 'rdx', 'rsi', 'r15'] + GS[:S] + TMP[:S]))) + ', ' + ', '.join(f'"xmm{k}"' for k in range(2 * NV + 4))
    init = (f'for (int j = 0; j < {NV}; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));'
            if zmm else f'for (int j = 0; j < {NV}; ++j) _mm256_storeu_si256((__m256i *)(c + 4 * j), _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)));')
    return f'''#define R_{name} {J(rnd)}
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t {name}(std::uint32_t steps, std::uint64_t seed) {{
    alignas(64) std::uint64_t c[{o} + {S} + 4];
    {init}
    for (int i = 0; i < {S}; ++i) c[{o} + i] = mix(seed + i);
    c[{o + S}] = GOLDEN + 3; c[{o + S + 1}] = C1; c[{o + S + 2}] = C2; c[{o + S + 3}] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile({J(pro)} "1:\\n\\t" R_{name} R_{name} "dec %%rcx\\n\\tjnz 1b\\n\\t" {J(epi)}
                 : "+c"(n) : "D"(p) : "memory", "cc", {clob});
    std::uint64_t s = 0;
    for (int k = 0; k < {o + S}; ++k) s += c[k];
    return s;
}}
'''
K = [('xy38', 3, 8, 0), ('xy38o0', 3, 8, 0, 'o0'), ('xy58', 5, 8, 0)]
open(sys.argv[1], 'w', newline='\n').write(''.join(kern(*k) for k in K))
