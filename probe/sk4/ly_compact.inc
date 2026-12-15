// ---- v68: lockstep ymm kernels (inline asm: op j of every vector adjacent, fixed order) ----
// Judge sk4 (Testing 88), ns/round with the SMT sibling busy on a scalar chain: LY2 2.549-2.555 vs 2.653-2.663 for
// the compiler-scheduled run_mixedq<0, 2> (GCC software-pipelines the two chains out of phase); LY2|S2 2.58-2.61 vs
// 2.70; LY2|LY2 3.18 vs 3.30. Alone (sibling idle) all shapes are equal (Y2 2.68), Z1u2 2.60.
static bool g_ly = true;
#define LY_A(j, b) "vpaddq %[" #b #j "], %[x" #j "], %[x" #j "]\n\t"
#define LY_C(j) "vpaddq %[one], %[b" #j "], %[c" #j "]\n\t"
#define LY_B(j) "vpaddq %[two], %[b" #j "], %[b" #j "]\n\t"
#define LY_S(j, k) "vpsrlq $" #k ", %[x" #j "], %[t" #j "]\n\t"
#define LY_X(j) "vpxor %[t" #j "], %[x" #j "], %[x" #j "]\n\t"
#define LY_M(j, m) "vpmullq %[" #m "], %[x" #j "], %[x" #j "]\n\t"
#define LY_R1(b, c2) LY_A(0, b) c2(0) LY_S(0, 30) LY_X(0) LY_M(0, m1) LY_S(0, 27) LY_X(0) LY_M(0, m2) LY_S(0, 31) LY_X(0)
#define LY_R2(b, c2) LY_A(0, b) LY_A(1, b) c2(0) c2(1) LY_S(0, 30) LY_S(1, 30) LY_X(0) LY_X(1) LY_M(0, m1) LY_M(1, m1) \
    LY_S(0, 27) LY_S(1, 27) LY_X(0) LY_X(1) LY_M(0, m2) LY_M(1, m2) LY_S(0, 31) LY_S(1, 31) LY_X(0) LY_X(1)
#define LY_IN [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [two] "v"(two)
template <int V> __attribute__((target("avx512f,avx512dq,avx512vl"))) static void run_ly(Lane *VL, std::uint32_t steps) {
    alignas(32) std::uint64_t tx[8], tb[8];
    for (int k = 0; k < 4 * V; ++k) tx[k] = VL[k].x, tb[k] = GOLDEN + VL[k].round;
    __m256i x0 = _mm256_load_si256((const __m256i *)tx), b0 = _mm256_load_si256((const __m256i *)tb), t0, c0;
    __m256i x1 = _mm256_load_si256((const __m256i *)(tx + 4)), b1 = _mm256_load_si256((const __m256i *)(tb + 4)), t1, c1;
    const __m256i m1 = _mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL), m2 = _mm256_set1_epi64x(0x94D049BB133111EBULL), one = _mm256_set1_epi64x(1), two = _mm256_set1_epi64x(2);
    for (std::uint32_t r = steps / 2; r; --r)
        if constexpr (V == 1) asm volatile(LY_R1(b, LY_C) LY_R1(c, LY_B) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [c0] "=&v"(c0) : LY_IN);
        else asm volatile(LY_R2(b, LY_C) LY_R2(c, LY_B)
                          : [x0] "+v"(x0), [x1] "+v"(x1), [b0] "+v"(b0), [b1] "+v"(b1), [t0] "=&v"(t0), [t1] "=&v"(t1), [c0] "=&v"(c0), [c1] "=&v"(c1)
                          : LY_IN);
    if (steps & 1) x0 = vmixq(_mm256_add_epi64(x0, b0)), x1 = vmixq(_mm256_add_epi64(x1, b1));
    _mm256_store_si256((__m256i *)tx, x0);
    _mm256_store_si256((__m256i *)(tx + 4), x1);
    for (int k = 0; k < 4 * V; ++k) VL[k].x = tx[k], VL[k].round += steps;
}
