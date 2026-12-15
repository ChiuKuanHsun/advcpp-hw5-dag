// v70: S2V4 (16-18 lanes) as ONE explicit-register asm loop (GCC allows at most 30 asm operands, run_lsy<2, 4> needs 35).
// Judge sk6 (T12, both siblings alike): 4.48 vs 4.65 ns/step for run_mixedq<2, 4> (lanes/ns per core 8.04 vs 7.71);
// next to a fast worker (pS2Y2) 4.23 vs 4.39 at +0.8% for the fast worker. (S3V6 in this form is 6% worse: not used.)
#define R_X24 "vpaddq %%ymm4, %%ymm0, %%ymm0\n\tvpaddq %%ymm5, %%ymm1, %%ymm1\n\tvpaddq %%ymm6, %%ymm2, %%ymm2\n\tvpaddq %%ymm7, %%ymm3, %%ymm3\n\tadd %%r10, %%r8\n\tadd %%r11, %%r9\n\tvpaddq %%ymm14, %%ymm4, %%ymm4\n\tvpaddq %%ymm14, %%ymm5, %%ymm5\n\tvpaddq %%ymm14, %%ymm6, %%ymm6\n\tvpaddq %%ymm14, %%ymm7, %%ymm7\n\tadd $1, %%r10\n\tadd $1, %%r11\n\tvpsrlq $30, %%ymm0, %%ymm8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tvpsrlq $30, %%ymm3, %%ymm11\n\tshrx %%r14, %%r8, %%rax\n\tshrx %%r14, %%r9, %%rdx\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\tvpmullq %%ymm12, %%ymm0, %%ymm0\n\tvpmullq %%ymm12, %%ymm1, %%ymm1\n\tvpmullq %%ymm12, %%ymm2, %%ymm2\n\tvpmullq %%ymm12, %%ymm3, %%ymm3\n\timul %%r12, %%r8\n\timul %%r12, %%r9\n\tvpsrlq $27, %%ymm0, %%ymm8\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\tshrx %%r15, %%r8, %%rax\n\tshrx %%r15, %%r9, %%rdx\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\tvpmullq %%ymm13, %%ymm0, %%ymm0\n\tvpmullq %%ymm13, %%ymm1, %%ymm1\n\tvpmullq %%ymm13, %%ymm2, %%ymm2\n\tvpmullq %%ymm13, %%ymm3, %%ymm3\n\timul %%r13, %%r8\n\timul %%r13, %%r9\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tvpsrlq $31, %%ymm2, %%ymm10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\tshrx %%rsi, %%r8, %%rax\n\tshrx %%rsi, %%r9, %%rdx\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"))) static void run_x24(Lane *SL, Lane *VL, std::uint32_t steps) {
    alignas(32) std::uint64_t c[39];
    for (int k = 0; k < 16; ++k) c[k] = VL[k].x, c[16 + k] = GOLDEN + VL[k].round;
    for (int i = 0; i < 2; ++i) c[32 + i] = SL[i].x, c[34 + i] = GOLDEN + SL[i].round;
    c[36] = 0xBF58476D1CE4E5B9ULL, c[37] = 0x94D049BB133111EBULL, c[38] = 1;
    std::uint64_t n = steps / 2, *p = c;
    if (n) asm volatile("vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tmov 280(%%rdi), %%r11\n\tvpbroadcastq 288(%%rdi), %%ymm12\n\tvpbroadcastq 296(%%rdi), %%ymm13\n\tvpbroadcastq 304(%%rdi), %%ymm14\n\tmov 288(%%rdi), %%r12\n\tmov 296(%%rdi), %%r13\n\tmov $30, %%r14\n\tmov $27, %%r15\n\tmov $31, %%rsi\n\t" "1:\n\t" R_X24 R_X24 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\t"
                        : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rdx", "rsi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
                          "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14");
    if (steps & 1) {
        for (int k = 0; k < 16; ++k) c[k] = mix(c[k] + GOLDEN + VL[k].round + (steps - 1));
        for (int i = 0; i < 2; ++i) c[32 + i] = mix(c[32 + i] + GOLDEN + SL[i].round + (steps - 1));
    }
    for (int k = 0; k < 16; ++k) VL[k].x = c[k], VL[k].round += steps;
    for (int i = 0; i < 2; ++i) SL[i].x = c[32 + i], SL[i].round += steps;
}
