// ---- v71: aligned / cohort kernels with 3 scalar lanes as explicit-register asm, op groups in lockstep ----
// Judge sk7 (T12, ns per lane-round for the whole chip): S3V8 aligned 0.01815-0.01823 vs 0.01856-0.01870 for
// run_aligned<3, 8, 4> (each op for all vectors back to back, then for the 3 scalar lanes; a proportional interleave of
// the same ops was 0.0184). ymm0-7 x, ymm8-15 temps, ymm16 round vector, ymm17/18 C1/C2, ymm19 = 1; scalar x r8-r10,
// temps rax/r11/r12, round b r13 (aligned: shared) or r13-r15 (cohort: own b each), shift counts rsi/rbx/rdx.
#define XA_LD(x, t, a) "vmovdqu 32*" #x "(%%rdi), %%ymm" #x "\n\t"
#define XA_ST(x, t, a) "vmovdqu %%ymm" #x ", 32*" #x "(%%rdi)\n\t"
#define XA_VA(x, t, a) "vpaddq %%ymm16, %%ymm" #x ", %%ymm" #x "\n\t"
#define XA_VS(x, t, k) "vpsrlq $" #k ", %%ymm" #x ", %%ymm" #t "\n\t"
#define XA_VX(x, t, a) "vpxorq %%ymm" #t ", %%ymm" #x ", %%ymm" #x "\n\t"
#define XA_VM(x, t, m) "vpmullq %%ymm" #m ", %%ymm" #x ", %%ymm" #x "\n\t"
#define XA_SA(x, t, b, a) "add %%" #b ", %%" #x "\n\t"
#define XA_SI(x, t, b, a) "add $1, %%" #b "\n\t"
#define XA_SS(x, t, b, c) "shrx %%" #c ", %%" #x ", %%" #t "\n\t"
#define XA_SX(x, t, b, a) "xor %%" #t ", %%" #x "\n\t"
#define XA_SM(x, t, b, m) "imul " #m "(%%rdi), %%" #x "\n\t"
#define XV1(M, a) M(0, 8, a)
#define XV2(M, a) XV1(M, a) M(1, 9, a)
#define XV3(M, a) XV2(M, a) M(2, 10, a)
#define XV4(M, a) XV3(M, a) M(3, 11, a)
#define XV5(M, a) XV4(M, a) M(4, 12, a)
#define XV6(M, a) XV5(M, a) M(5, 13, a)
#define XV7(M, a) XV6(M, a) M(6, 14, a)
#define XV8(M, a) XV7(M, a) M(7, 15, a)
#define XSA(M, a) M(r8, rax, r13, a) M(r9, r11, r13, a) M(r10, r12, r13, a)
#define XSC(M, a) M(r8, rax, r13, a) M(r9, r11, r14, a) M(r10, r12, r15, a)
#define XIA "add $1, %%r13\n\t"
#define XIC XSC(XA_SI, _)
#define XA_RND(XV, XS, XI) XV(XA_VA, _) "vpaddq %%ymm19, %%ymm16, %%ymm16\n\t" XS(XA_SA, _) XI \
    XV(XA_VS, 30) XS(XA_SS, rsi) XV(XA_VX, _) XS(XA_SX, _) XV(XA_VM, 17) XS(XA_SM, 312) \
    XV(XA_VS, 27) XS(XA_SS, rbx) XV(XA_VX, _) XS(XA_SX, _) XV(XA_VM, 18) XS(XA_SM, 320) \
    XV(XA_VS, 31) XS(XA_SS, rdx) XV(XA_VX, _) XS(XA_SX, _)
#define XA_ASM(XV, XS, XI) asm volatile(XV(XA_LD, _) "mov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\t" \
    "mov 280(%%rdi), %%r13\n\tmov 288(%%rdi), %%r14\n\tmov 296(%%rdi), %%r15\n\tvpbroadcastq 304(%%rdi), %%ymm16\n\t" \
    "vpbroadcastq 312(%%rdi), %%ymm17\n\tvpbroadcastq 320(%%rdi), %%ymm18\n\tvpbroadcastq 328(%%rdi), %%ymm19\n\t" \
    "mov $30, %%esi\n\tmov $27, %%ebx\n\tmov $31, %%edx\n\t1:\n\t" XA_RND(XV, XS, XI) XA_RND(XV, XS, XI) "dec %%rcx\n\tjnz 1b\n\t" \
    XV(XA_ST, _) "mov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\t" \
    : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "xmm0", \
      "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", \
      "xmm16", "xmm17", "xmm18", "xmm19")
static int g_xamin = 5; // smallest vector count that uses run_xa (DAG_XAMIN; 9 = off)
// 3 scalar + V ymm lanes, all vectors at one round (vb0 = GOLDEN + round); scalars at vb0 too (aligned) or at bs[i] (cohort)
template <int V, bool CO>
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"))) static void run_xa(std::uint64_t *xs, std::uint64_t *bs, std::uint64_t *xv,
                                                                              std::uint32_t steps, std::uint64_t vb0) {
    alignas(32) std::uint64_t c[42];
    for (int k = 0; k < 4 * V; ++k) c[k] = xv[k];
    for (int i = 0; i < 3; ++i) c[32 + i] = xs[i], c[35 + i] = CO ? bs[i] : vb0;
    c[38] = vb0, c[39] = 0xBF58476D1CE4E5B9ULL, c[40] = 0x94D049BB133111EBULL, c[41] = 1;
    std::uint64_t n = steps / 2, *p = c;
    if (n) {
#define XA_CASE(N) if constexpr (V == N) { if constexpr (CO) XA_ASM(XV##N, XSC, XIC); else XA_ASM(XV##N, XSA, XIA); }
        XA_CASE(1) XA_CASE(2) XA_CASE(3) XA_CASE(4) XA_CASE(5) XA_CASE(6) XA_CASE(7) XA_CASE(8)
#undef XA_CASE
    }
    const std::uint64_t r2 = steps & ~1u;
    if (steps & 1) {
        for (int k = 0; k < 4 * V; ++k) c[k] = mix(c[k] + vb0 + r2);
        for (int i = 0; i < 3; ++i) c[32 + i] = mix(c[32 + i] + c[35 + i] + r2);
    }
    for (int k = 0; k < 4 * V; ++k) xv[k] = c[k];
    for (int i = 0; i < 3; ++i) xs[i] = c[32 + i];
    if (CO) for (int i = 0; i < 3; ++i) bs[i] += steps;
}
template <bool CO> static bool run_xa_sv(int v, std::uint64_t *xs, std::uint64_t *bs, std::uint64_t *xv, std::uint32_t steps, std::uint64_t vb0) {
    if (v < g_xamin) return false;
    switch (v) {
    case 1: run_xa<1, CO>(xs, bs, xv, steps, vb0); return true;
    case 2: run_xa<2, CO>(xs, bs, xv, steps, vb0); return true;
    case 3: run_xa<3, CO>(xs, bs, xv, steps, vb0); return true;
    case 4: run_xa<4, CO>(xs, bs, xv, steps, vb0); return true;
    case 5: run_xa<5, CO>(xs, bs, xv, steps, vb0); return true;
    case 6: run_xa<6, CO>(xs, bs, xv, steps, vb0); return true;
    case 7: run_xa<7, CO>(xs, bs, xv, steps, vb0); return true;
    case 8: run_xa<8, CO>(xs, bs, xv, steps, vb0); return true;
    }
    return false;
}
