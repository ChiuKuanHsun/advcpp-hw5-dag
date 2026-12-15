// ---- v68: lockstep ymm kernels (inline asm: op j of every vector adjacent, fixed order) ----
// Judge sk4 (Testing 88), ns/round with the SMT sibling busy on a scalar chain: LY2 2.549-2.555 vs 2.653-2.663 for
// the compiler-scheduled run_mixedq<0, 2> (GCC software-pipelines the two chains out of phase); LY2|S2 2.58-2.61 vs
// 2.70; LY2|LY2 3.18 vs 3.30. Alone (sibling idle) all shapes are equal (Y2 2.68), Z1u2 2.60.
static bool g_ly = true;
__attribute__((target("avx512f,avx512dq,avx512vl"))) static void run_ly1(Lane *VL, std::uint32_t steps) {
    alignas(32) std::uint64_t tx[4], tb[4];
    for (int k = 0; k < 4; ++k) { tx[k] = VL[k].x; tb[k] = GOLDEN + VL[k].round; }
    __m256i x0 = _mm256_load_si256((const __m256i *)(tx + 0)), b0 = _mm256_load_si256((const __m256i *)(tb + 0)), t0, c0;
    const __m256i m1 = _mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL), m2 = _mm256_set1_epi64x(0x94D049BB133111EBULL), one = _mm256_set1_epi64x(1), two = _mm256_set1_epi64x(2);
    for (std::uint32_t r = steps / 2; r; --r)
        asm volatile(
            "vpaddq %[b0], %[x0], %[x0]\n\t"
            "vpaddq %[one], %[b0], %[c0]\n\t"
            "vpsrlq $30, %[x0], %[t0]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpmullq %[m1], %[x0], %[x0]\n\t"
            "vpsrlq $27, %[x0], %[t0]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpmullq %[m2], %[x0], %[x0]\n\t"
            "vpsrlq $31, %[x0], %[t0]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpaddq %[c0], %[x0], %[x0]\n\t"
            "vpaddq %[two], %[b0], %[b0]\n\t"
            "vpsrlq $30, %[x0], %[t0]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpmullq %[m1], %[x0], %[x0]\n\t"
            "vpsrlq $27, %[x0], %[t0]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpmullq %[m2], %[x0], %[x0]\n\t"
            "vpsrlq $31, %[x0], %[t0]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [c0] "=&v"(c0)
            : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [two] "v"(two));
    if (steps & 1) { x0 = vmixq(_mm256_add_epi64(x0, b0)); }
    _mm256_store_si256((__m256i *)(tx + 0), x0);
    for (int k = 0; k < 4; ++k) { VL[k].x = tx[k]; VL[k].round += steps; }
}
__attribute__((target("avx512f,avx512dq,avx512vl"))) static void run_ly2(Lane *VL, std::uint32_t steps) {
    alignas(32) std::uint64_t tx[8], tb[8];
    for (int k = 0; k < 8; ++k) { tx[k] = VL[k].x; tb[k] = GOLDEN + VL[k].round; }
    __m256i x0 = _mm256_load_si256((const __m256i *)(tx + 0)), x1 = _mm256_load_si256((const __m256i *)(tx + 4)), b0 = _mm256_load_si256((const __m256i *)(tb + 0)), b1 = _mm256_load_si256((const __m256i *)(tb + 4)), t0, t1, c0, c1;
    const __m256i m1 = _mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL), m2 = _mm256_set1_epi64x(0x94D049BB133111EBULL), one = _mm256_set1_epi64x(1), two = _mm256_set1_epi64x(2);
    for (std::uint32_t r = steps / 2; r; --r)
        asm volatile(
            "vpaddq %[b0], %[x0], %[x0]\n\t"
            "vpaddq %[b1], %[x1], %[x1]\n\t"
            "vpaddq %[one], %[b0], %[c0]\n\t"
            "vpaddq %[one], %[b1], %[c1]\n\t"
            "vpsrlq $30, %[x0], %[t0]\n\t"
            "vpsrlq $30, %[x1], %[t1]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpxor %[t1], %[x1], %[x1]\n\t"
            "vpmullq %[m1], %[x0], %[x0]\n\t"
            "vpmullq %[m1], %[x1], %[x1]\n\t"
            "vpsrlq $27, %[x0], %[t0]\n\t"
            "vpsrlq $27, %[x1], %[t1]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpxor %[t1], %[x1], %[x1]\n\t"
            "vpmullq %[m2], %[x0], %[x0]\n\t"
            "vpmullq %[m2], %[x1], %[x1]\n\t"
            "vpsrlq $31, %[x0], %[t0]\n\t"
            "vpsrlq $31, %[x1], %[t1]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpxor %[t1], %[x1], %[x1]\n\t"
            "vpaddq %[c0], %[x0], %[x0]\n\t"
            "vpaddq %[c1], %[x1], %[x1]\n\t"
            "vpaddq %[two], %[b0], %[b0]\n\t"
            "vpaddq %[two], %[b1], %[b1]\n\t"
            "vpsrlq $30, %[x0], %[t0]\n\t"
            "vpsrlq $30, %[x1], %[t1]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpxor %[t1], %[x1], %[x1]\n\t"
            "vpmullq %[m1], %[x0], %[x0]\n\t"
            "vpmullq %[m1], %[x1], %[x1]\n\t"
            "vpsrlq $27, %[x0], %[t0]\n\t"
            "vpsrlq $27, %[x1], %[t1]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpxor %[t1], %[x1], %[x1]\n\t"
            "vpmullq %[m2], %[x0], %[x0]\n\t"
            "vpmullq %[m2], %[x1], %[x1]\n\t"
            "vpsrlq $31, %[x0], %[t0]\n\t"
            "vpsrlq $31, %[x1], %[t1]\n\t"
            "vpxor %[t0], %[x0], %[x0]\n\t"
            "vpxor %[t1], %[x1], %[x1]\n\t"
            : [x0] "+v"(x0), [x1] "+v"(x1), [b0] "+v"(b0), [b1] "+v"(b1), [t0] "=&v"(t0), [t1] "=&v"(t1), [c0] "=&v"(c0), [c1] "=&v"(c1)
            : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [two] "v"(two));
    if (steps & 1) { x0 = vmixq(_mm256_add_epi64(x0, b0)); x1 = vmixq(_mm256_add_epi64(x1, b1)); }
    _mm256_store_si256((__m256i *)(tx + 0), x0); _mm256_store_si256((__m256i *)(tx + 4), x1);
    for (int k = 0; k < 8; ++k) { VL[k].x = tx[k]; VL[k].round += steps; }
}
