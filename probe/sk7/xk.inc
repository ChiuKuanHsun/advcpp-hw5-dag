#define R_x24o0 "vpaddq %%ymm4, %%ymm0, %%ymm0\n\tvpaddq %%ymm5, %%ymm1, %%ymm1\n\tvpaddq %%ymm6, %%ymm2, %%ymm2\n\tvpaddq %%ymm7, %%ymm3, %%ymm3\n\tadd %%r10, %%r8\n\tadd %%r11, %%r9\n\tvpaddq %%ymm14, %%ymm4, %%ymm4\n\tvpaddq %%ymm14, %%ymm5, %%ymm5\n\tvpaddq %%ymm14, %%ymm6, %%ymm6\n\tvpaddq %%ymm14, %%ymm7, %%ymm7\n\tadd $1, %%r10\n\tadd $1, %%r11\n\tvpsrlq $30, %%ymm0, %%ymm8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tvpsrlq $30, %%ymm3, %%ymm11\n\tshrx %%r14, %%r8, %%rax\n\tshrx %%r14, %%r9, %%rdx\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\tvpmullq %%ymm12, %%ymm0, %%ymm0\n\tvpmullq %%ymm12, %%ymm1, %%ymm1\n\tvpmullq %%ymm12, %%ymm2, %%ymm2\n\tvpmullq %%ymm12, %%ymm3, %%ymm3\n\timul %%r12, %%r8\n\timul %%r12, %%r9\n\tvpsrlq $27, %%ymm0, %%ymm8\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\tshrx %%r15, %%r8, %%rax\n\tshrx %%r15, %%r9, %%rdx\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\tvpmullq %%ymm13, %%ymm0, %%ymm0\n\tvpmullq %%ymm13, %%ymm1, %%ymm1\n\tvpmullq %%ymm13, %%ymm2, %%ymm2\n\tvpmullq %%ymm13, %%ymm3, %%ymm3\n\timul %%r13, %%r8\n\timul %%r13, %%r9\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tvpsrlq $31, %%ymm2, %%ymm10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\tshrx %%rsi, %%r8, %%rax\n\tshrx %%rsi, %%r9, %%rdx\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\t"
TGT __attribute__((noinline)) u64 x24o0(u64 iters, u64 seed) {
  alignas(32) u64 c[8 * 4 + 2 * 2 + 3];
  for (int j = 0; j < 4; ++j) { _mm256_store_si256((__m256i *)(c + 4 * j), VY::init(seed * 64 + 8 * j)); _mm256_store_si256((__m256i *)(c + 4 * 4 + 4 * j), VY::set1(GOLDEN + 3 * j)); }
  for (int i = 0; i < 2; ++i) { c[8 * 4 + i] = mix(seed * 64 + 100 + i); c[8 * 4 + 2 + i] = GOLDEN + 5 * i; }
  c[8 * 4 + 2 * 2] = C1; c[8 * 4 + 2 * 2 + 1] = C2; c[8 * 4 + 2 * 2 + 2] = 1;
  u64 n = iters; u64 *p = c;
  asm volatile(
      "vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tmov 280(%%rdi), %%r11\n\tvpbroadcastq 288(%%rdi), %%ymm12\n\tvpbroadcastq 296(%%rdi), %%ymm13\n\tvpbroadcastq 304(%%rdi), %%ymm14\n\tmov 288(%%rdi), %%r12\n\tmov 296(%%rdi), %%r13\n\tmov $30, %%r14\n\tmov $27, %%r15\n\tmov $31, %%rsi\n\t" "1:\n\t" R_x24o0 R_x24o0 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tvzeroupper\n\t"
      : "+c"(n) : "D"(p) : "memory", "cc", "r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rdx", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14");
  u64 r = 0;
  for (int j = 0; j < 4; ++j) r += VY::fold(_mm256_load_si256((const __m256i *)(c + 4 * j))) * (2 * j + 1);
  for (int i = 0; i < 2; ++i) r += c[8 * 4 + i] * (7 + 2 * i);
  return r;
}
#define R_x22o0 "vpaddq %%ymm2, %%ymm0, %%ymm0\n\tvpaddq %%ymm3, %%ymm1, %%ymm1\n\tadd %%r10, %%r8\n\tadd %%r11, %%r9\n\tvpaddq %%ymm8, %%ymm2, %%ymm2\n\tvpaddq %%ymm8, %%ymm3, %%ymm3\n\tadd $1, %%r10\n\tadd $1, %%r11\n\tvpsrlq $30, %%ymm0, %%ymm4\n\tvpsrlq $30, %%ymm1, %%ymm5\n\tshrx %%r14, %%r8, %%rax\n\tshrx %%r14, %%r9, %%rdx\n\tvpxor %%ymm4, %%ymm0, %%ymm0\n\tvpxor %%ymm5, %%ymm1, %%ymm1\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\tvpmullq %%ymm6, %%ymm0, %%ymm0\n\tvpmullq %%ymm6, %%ymm1, %%ymm1\n\timul %%r12, %%r8\n\timul %%r12, %%r9\n\tvpsrlq $27, %%ymm0, %%ymm4\n\tvpsrlq $27, %%ymm1, %%ymm5\n\tshrx %%r15, %%r8, %%rax\n\tshrx %%r15, %%r9, %%rdx\n\tvpxor %%ymm4, %%ymm0, %%ymm0\n\tvpxor %%ymm5, %%ymm1, %%ymm1\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\tvpmullq %%ymm7, %%ymm0, %%ymm0\n\tvpmullq %%ymm7, %%ymm1, %%ymm1\n\timul %%r13, %%r8\n\timul %%r13, %%r9\n\tvpsrlq $31, %%ymm0, %%ymm4\n\tvpsrlq $31, %%ymm1, %%ymm5\n\tshrx %%rsi, %%r8, %%rax\n\tshrx %%rsi, %%r9, %%rdx\n\tvpxor %%ymm4, %%ymm0, %%ymm0\n\tvpxor %%ymm5, %%ymm1, %%ymm1\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\t"
TGT __attribute__((noinline)) u64 x22o0(u64 iters, u64 seed) {
  alignas(32) u64 c[8 * 2 + 2 * 2 + 3];
  for (int j = 0; j < 2; ++j) { _mm256_store_si256((__m256i *)(c + 4 * j), VY::init(seed * 64 + 8 * j)); _mm256_store_si256((__m256i *)(c + 4 * 2 + 4 * j), VY::set1(GOLDEN + 3 * j)); }
  for (int i = 0; i < 2; ++i) { c[8 * 2 + i] = mix(seed * 64 + 100 + i); c[8 * 2 + 2 + i] = GOLDEN + 5 * i; }
  c[8 * 2 + 2 * 2] = C1; c[8 * 2 + 2 * 2 + 1] = C2; c[8 * 2 + 2 * 2 + 2] = 1;
  u64 n = iters; u64 *p = c;
  asm volatile(
      "vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tmov 128(%%rdi), %%r8\n\tmov 136(%%rdi), %%r9\n\tmov 144(%%rdi), %%r10\n\tmov 152(%%rdi), %%r11\n\tvpbroadcastq 160(%%rdi), %%ymm6\n\tvpbroadcastq 168(%%rdi), %%ymm7\n\tvpbroadcastq 176(%%rdi), %%ymm8\n\tmov 160(%%rdi), %%r12\n\tmov 168(%%rdi), %%r13\n\tmov $30, %%r14\n\tmov $27, %%r15\n\tmov $31, %%rsi\n\t" "1:\n\t" R_x22o0 R_x22o0 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tmov %%r8, 128(%%rdi)\n\tmov %%r9, 136(%%rdi)\n\tvzeroupper\n\t"
      : "+c"(n) : "D"(p) : "memory", "cc", "r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rdx", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8");
  u64 r = 0;
  for (int j = 0; j < 2; ++j) r += VY::fold(_mm256_load_si256((const __m256i *)(c + 4 * j))) * (2 * j + 1);
  for (int i = 0; i < 2; ++i) r += c[8 * 2 + i] * (7 + 2 * i);
  return r;
}
#define R_x33o0 "vpaddq %%ymm3, %%ymm0, %%ymm0\n\tvpaddq %%ymm4, %%ymm1, %%ymm1\n\tvpaddq %%ymm5, %%ymm2, %%ymm2\n\tadd %%r11, %%r8\n\tadd %%r12, %%r9\n\tadd %%r13, %%r10\n\tvpaddq %%ymm11, %%ymm3, %%ymm3\n\tvpaddq %%ymm11, %%ymm4, %%ymm4\n\tvpaddq %%ymm11, %%ymm5, %%ymm5\n\tadd $1, %%r11\n\tadd $1, %%r12\n\tadd $1, %%r13\n\tvpsrlq $30, %%ymm0, %%ymm6\n\tvpsrlq $30, %%ymm1, %%ymm7\n\tvpsrlq $30, %%ymm2, %%ymm8\n\tmov %%r8, %%rax\n\tshr $30, %%rax\n\tmov %%r9, %%rdx\n\tshr $30, %%rdx\n\tmov %%r10, %%rsi\n\tshr $30, %%rsi\n\tvpxor %%ymm6, %%ymm0, %%ymm0\n\tvpxor %%ymm7, %%ymm1, %%ymm1\n\tvpxor %%ymm8, %%ymm2, %%ymm2\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\txor %%rsi, %%r10\n\tvpmullq %%ymm9, %%ymm0, %%ymm0\n\tvpmullq %%ymm9, %%ymm1, %%ymm1\n\tvpmullq %%ymm9, %%ymm2, %%ymm2\n\timul %%r14, %%r8\n\timul %%r14, %%r9\n\timul %%r14, %%r10\n\tvpsrlq $27, %%ymm0, %%ymm6\n\tvpsrlq $27, %%ymm1, %%ymm7\n\tvpsrlq $27, %%ymm2, %%ymm8\n\tmov %%r8, %%rax\n\tshr $27, %%rax\n\tmov %%r9, %%rdx\n\tshr $27, %%rdx\n\tmov %%r10, %%rsi\n\tshr $27, %%rsi\n\tvpxor %%ymm6, %%ymm0, %%ymm0\n\tvpxor %%ymm7, %%ymm1, %%ymm1\n\tvpxor %%ymm8, %%ymm2, %%ymm2\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\txor %%rsi, %%r10\n\tvpmullq %%ymm10, %%ymm0, %%ymm0\n\tvpmullq %%ymm10, %%ymm1, %%ymm1\n\tvpmullq %%ymm10, %%ymm2, %%ymm2\n\timul %%r15, %%r8\n\timul %%r15, %%r9\n\timul %%r15, %%r10\n\tvpsrlq $31, %%ymm0, %%ymm6\n\tvpsrlq $31, %%ymm1, %%ymm7\n\tvpsrlq $31, %%ymm2, %%ymm8\n\tmov %%r8, %%rax\n\tshr $31, %%rax\n\tmov %%r9, %%rdx\n\tshr $31, %%rdx\n\tmov %%r10, %%rsi\n\tshr $31, %%rsi\n\tvpxor %%ymm6, %%ymm0, %%ymm0\n\tvpxor %%ymm7, %%ymm1, %%ymm1\n\tvpxor %%ymm8, %%ymm2, %%ymm2\n\txor %%rax, %%r8\n\txor %%rdx, %%r9\n\txor %%rsi, %%r10\n\t"
TGT __attribute__((noinline)) u64 x33o0(u64 iters, u64 seed) {
  alignas(32) u64 c[8 * 3 + 2 * 3 + 3];
  for (int j = 0; j < 3; ++j) { _mm256_store_si256((__m256i *)(c + 4 * j), VY::init(seed * 64 + 8 * j)); _mm256_store_si256((__m256i *)(c + 4 * 3 + 4 * j), VY::set1(GOLDEN + 3 * j)); }
  for (int i = 0; i < 3; ++i) { c[8 * 3 + i] = mix(seed * 64 + 100 + i); c[8 * 3 + 3 + i] = GOLDEN + 5 * i; }
  c[8 * 3 + 2 * 3] = C1; c[8 * 3 + 2 * 3 + 1] = C2; c[8 * 3 + 2 * 3 + 2] = 1;
  u64 n = iters; u64 *p = c;
  asm volatile(
      "vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tmov 192(%%rdi), %%r8\n\tmov 200(%%rdi), %%r9\n\tmov 208(%%rdi), %%r10\n\tmov 216(%%rdi), %%r11\n\tmov 224(%%rdi), %%r12\n\tmov 232(%%rdi), %%r13\n\tvpbroadcastq 240(%%rdi), %%ymm9\n\tvpbroadcastq 248(%%rdi), %%ymm10\n\tvpbroadcastq 256(%%rdi), %%ymm11\n\tmov 240(%%rdi), %%r14\n\tmov 248(%%rdi), %%r15\n\t" "1:\n\t" R_x33o0 R_x33o0 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tmov %%r8, 192(%%rdi)\n\tmov %%r9, 200(%%rdi)\n\tmov %%r10, 208(%%rdi)\n\tvzeroupper\n\t"
      : "+c"(n) : "D"(p) : "memory", "cc", "r10", "r11", "r12", "r13", "r14", "r15", "r8", "r9", "rax", "rdx", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
  u64 r = 0;
  for (int j = 0; j < 3; ++j) r += VY::fold(_mm256_load_si256((const __m256i *)(c + 4 * j))) * (2 * j + 1);
  for (int i = 0; i < 3; ++i) r += c[8 * 3 + i] * (7 + 2 * i);
  return r;
}
#define R_x04o0 "vpaddq %%ymm4, %%ymm0, %%ymm0\n\tvpaddq %%ymm5, %%ymm1, %%ymm1\n\tvpaddq %%ymm6, %%ymm2, %%ymm2\n\tvpaddq %%ymm7, %%ymm3, %%ymm3\n\tvpaddq %%ymm14, %%ymm4, %%ymm4\n\tvpaddq %%ymm14, %%ymm5, %%ymm5\n\tvpaddq %%ymm14, %%ymm6, %%ymm6\n\tvpaddq %%ymm14, %%ymm7, %%ymm7\n\tvpsrlq $30, %%ymm0, %%ymm8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tvpsrlq $30, %%ymm3, %%ymm11\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\tvpmullq %%ymm12, %%ymm0, %%ymm0\n\tvpmullq %%ymm12, %%ymm1, %%ymm1\n\tvpmullq %%ymm12, %%ymm2, %%ymm2\n\tvpmullq %%ymm12, %%ymm3, %%ymm3\n\tvpsrlq $27, %%ymm0, %%ymm8\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\tvpmullq %%ymm13, %%ymm0, %%ymm0\n\tvpmullq %%ymm13, %%ymm1, %%ymm1\n\tvpmullq %%ymm13, %%ymm2, %%ymm2\n\tvpmullq %%ymm13, %%ymm3, %%ymm3\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tvpsrlq $31, %%ymm2, %%ymm10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\t"
TGT __attribute__((noinline)) u64 x04o0(u64 iters, u64 seed) {
  alignas(32) u64 c[8 * 4 + 2 * 0 + 3];
  for (int j = 0; j < 4; ++j) { _mm256_store_si256((__m256i *)(c + 4 * j), VY::init(seed * 64 + 8 * j)); _mm256_store_si256((__m256i *)(c + 4 * 4 + 4 * j), VY::set1(GOLDEN + 3 * j)); }
  for (int i = 0; i < 0; ++i) { c[8 * 4 + i] = mix(seed * 64 + 100 + i); c[8 * 4 + 0 + i] = GOLDEN + 5 * i; }
  c[8 * 4 + 2 * 0] = C1; c[8 * 4 + 2 * 0 + 1] = C2; c[8 * 4 + 2 * 0 + 2] = 1;
  u64 n = iters; u64 *p = c;
  asm volatile(
      "vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tvpbroadcastq 256(%%rdi), %%ymm12\n\tvpbroadcastq 264(%%rdi), %%ymm13\n\tvpbroadcastq 272(%%rdi), %%ymm14\n\tmov 256(%%rdi), %%r12\n\tmov 264(%%rdi), %%r13\n\tmov $30, %%r14\n\tmov $27, %%r15\n\tmov $31, %%rsi\n\t" "1:\n\t" R_x04o0 R_x04o0 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tvzeroupper\n\t"
      : "+c"(n) : "D"(p) : "memory", "cc", "r12", "r13", "r14", "r15", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14");
  u64 r = 0;
  for (int j = 0; j < 4; ++j) r += VY::fold(_mm256_load_si256((const __m256i *)(c + 4 * j))) * (2 * j + 1);
  for (int i = 0; i < 0; ++i) r += c[8 * 4 + i] * (7 + 2 * i);
  return r;
}
#define R_x03o0 "vpaddq %%ymm3, %%ymm0, %%ymm0\n\tvpaddq %%ymm4, %%ymm1, %%ymm1\n\tvpaddq %%ymm5, %%ymm2, %%ymm2\n\tvpaddq %%ymm11, %%ymm3, %%ymm3\n\tvpaddq %%ymm11, %%ymm4, %%ymm4\n\tvpaddq %%ymm11, %%ymm5, %%ymm5\n\tvpsrlq $30, %%ymm0, %%ymm6\n\tvpsrlq $30, %%ymm1, %%ymm7\n\tvpsrlq $30, %%ymm2, %%ymm8\n\tvpxor %%ymm6, %%ymm0, %%ymm0\n\tvpxor %%ymm7, %%ymm1, %%ymm1\n\tvpxor %%ymm8, %%ymm2, %%ymm2\n\tvpmullq %%ymm9, %%ymm0, %%ymm0\n\tvpmullq %%ymm9, %%ymm1, %%ymm1\n\tvpmullq %%ymm9, %%ymm2, %%ymm2\n\tvpsrlq $27, %%ymm0, %%ymm6\n\tvpsrlq $27, %%ymm1, %%ymm7\n\tvpsrlq $27, %%ymm2, %%ymm8\n\tvpxor %%ymm6, %%ymm0, %%ymm0\n\tvpxor %%ymm7, %%ymm1, %%ymm1\n\tvpxor %%ymm8, %%ymm2, %%ymm2\n\tvpmullq %%ymm10, %%ymm0, %%ymm0\n\tvpmullq %%ymm10, %%ymm1, %%ymm1\n\tvpmullq %%ymm10, %%ymm2, %%ymm2\n\tvpsrlq $31, %%ymm0, %%ymm6\n\tvpsrlq $31, %%ymm1, %%ymm7\n\tvpsrlq $31, %%ymm2, %%ymm8\n\tvpxor %%ymm6, %%ymm0, %%ymm0\n\tvpxor %%ymm7, %%ymm1, %%ymm1\n\tvpxor %%ymm8, %%ymm2, %%ymm2\n\t"
TGT __attribute__((noinline)) u64 x03o0(u64 iters, u64 seed) {
  alignas(32) u64 c[8 * 3 + 2 * 0 + 3];
  for (int j = 0; j < 3; ++j) { _mm256_store_si256((__m256i *)(c + 4 * j), VY::init(seed * 64 + 8 * j)); _mm256_store_si256((__m256i *)(c + 4 * 3 + 4 * j), VY::set1(GOLDEN + 3 * j)); }
  for (int i = 0; i < 0; ++i) { c[8 * 3 + i] = mix(seed * 64 + 100 + i); c[8 * 3 + 0 + i] = GOLDEN + 5 * i; }
  c[8 * 3 + 2 * 0] = C1; c[8 * 3 + 2 * 0 + 1] = C2; c[8 * 3 + 2 * 0 + 2] = 1;
  u64 n = iters; u64 *p = c;
  asm volatile(
      "vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvpbroadcastq 192(%%rdi), %%ymm9\n\tvpbroadcastq 200(%%rdi), %%ymm10\n\tvpbroadcastq 208(%%rdi), %%ymm11\n\tmov 192(%%rdi), %%r12\n\tmov 200(%%rdi), %%r13\n\tmov $30, %%r14\n\tmov $27, %%r15\n\tmov $31, %%rsi\n\t" "1:\n\t" R_x03o0 R_x03o0 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvzeroupper\n\t"
      : "+c"(n) : "D"(p) : "memory", "cc", "r12", "r13", "r14", "r15", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
  u64 r = 0;
  for (int j = 0; j < 3; ++j) r += VY::fold(_mm256_load_si256((const __m256i *)(c + 4 * j))) * (2 * j + 1);
  for (int i = 0; i < 0; ++i) r += c[8 * 3 + i] * (7 + 2 * i);
  return r;
}
#define R_x14o0 "vpaddq %%ymm4, %%ymm0, %%ymm0\n\tvpaddq %%ymm5, %%ymm1, %%ymm1\n\tvpaddq %%ymm6, %%ymm2, %%ymm2\n\tvpaddq %%ymm7, %%ymm3, %%ymm3\n\tadd %%r10, %%r8\n\tvpaddq %%ymm14, %%ymm4, %%ymm4\n\tvpaddq %%ymm14, %%ymm5, %%ymm5\n\tvpaddq %%ymm14, %%ymm6, %%ymm6\n\tvpaddq %%ymm14, %%ymm7, %%ymm7\n\tadd $1, %%r10\n\tvpsrlq $30, %%ymm0, %%ymm8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tvpsrlq $30, %%ymm3, %%ymm11\n\tshrx %%r14, %%r8, %%rax\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\tvpmullq %%ymm12, %%ymm0, %%ymm0\n\tvpmullq %%ymm12, %%ymm1, %%ymm1\n\tvpmullq %%ymm12, %%ymm2, %%ymm2\n\tvpmullq %%ymm12, %%ymm3, %%ymm3\n\timul %%r12, %%r8\n\tvpsrlq $27, %%ymm0, %%ymm8\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\tshrx %%r15, %%r8, %%rax\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\tvpmullq %%ymm13, %%ymm0, %%ymm0\n\tvpmullq %%ymm13, %%ymm1, %%ymm1\n\tvpmullq %%ymm13, %%ymm2, %%ymm2\n\tvpmullq %%ymm13, %%ymm3, %%ymm3\n\timul %%r13, %%r8\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tvpsrlq $31, %%ymm2, %%ymm10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\tshrx %%rsi, %%r8, %%rax\n\tvpxor %%ymm8, %%ymm0, %%ymm0\n\tvpxor %%ymm9, %%ymm1, %%ymm1\n\tvpxor %%ymm10, %%ymm2, %%ymm2\n\tvpxor %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\t"
TGT __attribute__((noinline)) u64 x14o0(u64 iters, u64 seed) {
  alignas(32) u64 c[8 * 4 + 2 * 1 + 3];
  for (int j = 0; j < 4; ++j) { _mm256_store_si256((__m256i *)(c + 4 * j), VY::init(seed * 64 + 8 * j)); _mm256_store_si256((__m256i *)(c + 4 * 4 + 4 * j), VY::set1(GOLDEN + 3 * j)); }
  for (int i = 0; i < 1; ++i) { c[8 * 4 + i] = mix(seed * 64 + 100 + i); c[8 * 4 + 1 + i] = GOLDEN + 5 * i; }
  c[8 * 4 + 2 * 1] = C1; c[8 * 4 + 2 * 1 + 1] = C2; c[8 * 4 + 2 * 1 + 2] = 1;
  u64 n = iters; u64 *p = c;
  asm volatile(
      "vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r10\n\tvpbroadcastq 272(%%rdi), %%ymm12\n\tvpbroadcastq 280(%%rdi), %%ymm13\n\tvpbroadcastq 288(%%rdi), %%ymm14\n\tmov 272(%%rdi), %%r12\n\tmov 280(%%rdi), %%r13\n\tmov $30, %%r14\n\tmov $27, %%r15\n\tmov $31, %%rsi\n\t" "1:\n\t" R_x14o0 R_x14o0 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tvzeroupper\n\t"
      : "+c"(n) : "D"(p) : "memory", "cc", "r10", "r12", "r13", "r14", "r15", "r8", "rax", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14");
  u64 r = 0;
  for (int j = 0; j < 4; ++j) r += VY::fold(_mm256_load_si256((const __m256i *)(c + 4 * j))) * (2 * j + 1);
  for (int i = 0; i < 1; ++i) r += c[8 * 4 + i] * (7 + 2 * i);
  return r;
}
