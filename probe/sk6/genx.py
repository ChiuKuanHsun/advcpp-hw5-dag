# v70: explicit-register lockstep S2V4 kernel (judge sk6: T12 4.48 vs 4.65 ns/step for run_mixedq<2,4>)
import sys
V, S = 4, 2
yx = lambda j: f'%%ymm{j}'; yb = lambda j: f'%%ymm{V + j}'; yt = lambda j: f'%%ymm{2 * V + j}'
M1, M2, ONE = '%%ymm12', '%%ymm13', '%%ymm14'
SX = ['%%r8', '%%r9']; SB = ['%%r10', '%%r11']; ST = ['%%rax', '%%rdx']; SM1, SM2 = '%%r12', '%%r13'
CS = {30: '%%r14', 27: '%%r15', 31: '%%rsi'}
def vop(op, j):
    if op == 'A': return f'vpaddq {yb(j)}, {yx(j)}, {yx(j)}'
    if op == 'I': return f'vpaddq {ONE}, {yb(j)}, {yb(j)}'
    if op[0] == 'S': return f'vpsrlq ${op[1:]}, {yx(j)}, {yt(j)}'
    if op == 'X': return f'vpxor {yt(j)}, {yx(j)}, {yx(j)}'
    return f'vpmullq {M1 if op == "M1" else M2}, {yx(j)}, {yx(j)}'
def sop(op, i):
    if op == 'A': return f'add {SB[i]}, {SX[i]}'
    if op == 'I': return f'add $1, {SB[i]}'
    if op[0] == 'S': return f'shrx {CS[int(op[1:])]}, {SX[i]}, {ST[i]}'
    if op == 'X': return f'xor {ST[i]}, {SX[i]}'
    return f'imul {SM1 if op == "M1" else SM2}, {SX[i]}'
rnd = []
for op in ['A', 'I', 'S30', 'X', 'M1', 'S27', 'X', 'M2', 'S31', 'X']:
    rnd += [vop(op, j) for j in range(V)] + [sop(op, i) for i in range(S)]
pro = [f'vmovdqu {32 * j}(%%rdi), {yx(j)}' for j in range(V)] + [f'vmovdqu {32 * (V + j)}(%%rdi), {yb(j)}' for j in range(V)]
pro += [f'mov {256 + 8 * i}(%%rdi), {SX[i]}' for i in range(S)] + [f'mov {272 + 8 * i}(%%rdi), {SB[i]}' for i in range(S)]
pro += [f'vpbroadcastq 288(%%rdi), {M1}', f'vpbroadcastq 296(%%rdi), {M2}', f'vpbroadcastq 304(%%rdi), {ONE}', f'mov 288(%%rdi), {SM1}', f'mov 296(%%rdi), {SM2}']
pro += [f'mov ${k}, {r}' for k, r in CS.items()]
epi = [f'vmovdqu {yx(j)}, {32 * j}(%%rdi)' for j in range(V)] + [f'mov {SX[i]}, {256 + 8 * i}(%%rdi)' for i in range(S)]
J = lambda ls: '"' + ''.join(l + '\\n\\t' for l in ls) + '"'
out = f'''// v70: S2V4 (16-18 lanes) as ONE explicit-register asm loop (GCC allows at most 30 asm operands, run_lsy<2, 4> needs 35).
// Judge sk6 (T12, both siblings alike): 4.48 vs 4.65 ns/step for run_mixedq<2, 4> (lanes/ns per core 8.04 vs 7.71);
// next to a fast worker (pS2Y2) 4.23 vs 4.39 at +0.8% for the fast worker. (S3V6 in this form is 6% worse: not used.)
#define R_X24 {J(rnd)}
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"))) static void run_x24(Lane *SL, Lane *VL, std::uint32_t steps) {{
    alignas(32) std::uint64_t c[39];
    for (int k = 0; k < 16; ++k) c[k] = VL[k].x, c[16 + k] = GOLDEN + VL[k].round;
    for (int i = 0; i < 2; ++i) c[32 + i] = SL[i].x, c[34 + i] = GOLDEN + SL[i].round;
    c[36] = 0xBF58476D1CE4E5B9ULL, c[37] = 0x94D049BB133111EBULL, c[38] = 1;
    std::uint64_t n = steps / 2, *p = c;
    if (n) asm volatile({J(pro)} "1:\\n\\t" R_X24 R_X24 "dec %%rcx\\n\\tjnz 1b\\n\\t" {J(epi)}
                        : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rdx", "rsi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
                          "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14");
    if (steps & 1) {{
        for (int k = 0; k < 16; ++k) c[k] = mix(c[k] + GOLDEN + VL[k].round + (steps - 1));
        for (int i = 0; i < 2; ++i) c[32 + i] = mix(c[32 + i] + GOLDEN + SL[i].round + (steps - 1));
    }}
    for (int k = 0; k < 16; ++k) VL[k].x = c[k], VL[k].round += steps;
    for (int i = 0; i < 2; ++i) SL[i].x = c[32 + i], SL[i].round += steps;
}}
'''
open(sys.argv[1], 'w', newline='\n').write(out)
