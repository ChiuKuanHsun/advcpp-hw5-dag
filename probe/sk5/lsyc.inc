// ---- v68/v69: lockstep kernels (inline asm: op j of every chain adjacent, fixed order; scalar ops after vector) ----
// Judge sk4/sk5: with a busy SMT sibling GCC's software-pipelined order of run_mixedq loses 3-5%: pair LY2|S1 2.55 vs
// 2.65 ns/round; T12 (both siblings alike) Y2 3.15 vs 3.30, S1Y2 3.18 vs 3.35, Y3 3.77 vs 3.90, S1Y3 3.79 vs 3.84,
// S2Y3 3.83 vs 3.90, Y4 4.43 vs 4.57 (S2Y2 is worse: 3.61 vs 3.49). Alone (sibling idle) all shapes are equal.
static bool g_ly = true, g_ly12 = true;
#define LV_A(j, a) "vpaddq %[b" #j "], %[x" #j "], %[x" #j "]\n\t"
#define LV_I(j, a) "vpaddq %[one], %[b" #j "], %[b" #j "]\n\t"
#define LV_S(j, k) "vpsrlq $" #k ", %[x" #j "], %[t" #j "]\n\t"
#define LV_X(j, a) "vpxor %[t" #j "], %[x" #j "], %[x" #j "]\n\t"
#define LV_M(j, m) "vpmullq %[" #m "], %[x" #j "], %[x" #j "]\n\t"
#define LS_A(i, a) "add %[sb" #i "], %[sx" #i "]\n\t"
#define LS_I(i, a) "add $1, %[sb" #i "]\n\t"
#define LS_S(i, k) "mov %[sx" #i "], %[st" #i "]\n\tshr $" #k ", %[st" #i "]\n\t"
#define LS_X(i, a) "xor %[st" #i "], %[sx" #i "]\n\t"
#define LS_M(i, m) "imul %[s" #m "], %[sx" #i "]\n\t"
#define FV1(M, a) M(0, a)
#define FV2(M, a) M(0, a) M(1, a)
#define FV3(M, a) FV2(M, a) M(2, a)
#define FV4(M, a) FV3(M, a) M(3, a)
#define FS0(M, a)
#define FS1(M, a) M(0, a)
#define FS2(M, a) M(0, a) M(1, a)
#define LRND(FV, FS) FV(LV_A, _) FS(LS_A, _) FV(LV_I, _) FS(LS_I, _) FV(LV_S, 30) FS(LS_S, 30) FV(LV_X, _) FS(LS_X, _) \
    FV(LV_M, m1) FS(LS_M, m1) FV(LV_S, 27) FS(LS_S, 27) FV(LV_X, _) FS(LS_X, _) FV(LV_M, m2) FS(LS_M, m2) FV(LV_S, 31) \
    FS(LS_S, 31) FV(LV_X, _) FS(LS_X, _)
#define LY_IN [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2)
template <int S, int V>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static void run_lsy(Lane *SL, Lane *VL, std::uint32_t steps) {
    alignas(32) std::uint64_t tx[16], tb[16];
    std::uint64_t sx0 = 0, sx1 = 0, sb0 = 0, sb1 = 0, st0, st1, sm1 = 0xBF58476D1CE4E5B9ULL, sm2 = 0x94D049BB133111EBULL;
    if (S > 0) sx0 = SL[0].x, sb0 = GOLDEN + SL[0].round;
    if (S > 1) sx1 = SL[1].x, sb1 = GOLDEN + SL[1].round;
    for (int k = 0; k < 4 * V; ++k) tx[k] = VL[k].x, tb[k] = GOLDEN + VL[k].round;
    __m256i x0, x1, x2, x3, b0, b1, b2, b3, t0, t1, t2, t3;
    x0 = _mm256_load_si256((const __m256i *)tx), b0 = _mm256_load_si256((const __m256i *)tb);
    if (V > 1) x1 = _mm256_load_si256((const __m256i *)(tx + 4)), b1 = _mm256_load_si256((const __m256i *)(tb + 4));
    if (V > 2) x2 = _mm256_load_si256((const __m256i *)(tx + 8)), b2 = _mm256_load_si256((const __m256i *)(tb + 8));
    if (V > 3) x3 = _mm256_load_si256((const __m256i *)(tx + 12)), b3 = _mm256_load_si256((const __m256i *)(tb + 12));
    const __m256i m1 = _mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL), m2 = _mm256_set1_epi64x(0x94D049BB133111EBULL), one = _mm256_set1_epi64x(1);
    asm volatile("" : "+r"(sm1), "+r"(sm2));
    for (std::uint32_t r = steps / 2; r; --r) {
        if constexpr (S == 0 && V == 1) asm volatile(LRND(FV1, FS0) LRND(FV1, FS0) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0) : LY_IN : "cc");
        else if constexpr (S == 0 && V == 2) asm volatile(LRND(FV2, FS0) LRND(FV2, FS0) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [x1] "+v"(x1), [b1] "+v"(b1), [t1] "=&v"(t1) : LY_IN : "cc");
        else if constexpr (S == 1 && V == 2) asm volatile(LRND(FV2, FS1) LRND(FV2, FS1) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [x1] "+v"(x1), [b1] "+v"(b1), [t1] "=&v"(t1), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0) : LY_IN : "cc");
        else if constexpr (S == 0 && V == 3) asm volatile(LRND(FV3, FS0) LRND(FV3, FS0) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [x1] "+v"(x1), [b1] "+v"(b1), [t1] "=&v"(t1), [x2] "+v"(x2), [b2] "+v"(b2), [t2] "=&v"(t2) : LY_IN : "cc");
        else if constexpr (S == 1 && V == 3) asm volatile(LRND(FV3, FS1) LRND(FV3, FS1) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [x1] "+v"(x1), [b1] "+v"(b1), [t1] "=&v"(t1), [x2] "+v"(x2), [b2] "+v"(b2), [t2] "=&v"(t2), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0) : LY_IN : "cc");
        else if constexpr (S == 2 && V == 3) asm volatile(LRND(FV3, FS2) LRND(FV3, FS2) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [x1] "+v"(x1), [b1] "+v"(b1), [t1] "=&v"(t1), [x2] "+v"(x2), [b2] "+v"(b2), [t2] "=&v"(t2), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0), [sx1] "+r"(sx1), [sb1] "+r"(sb1), [st1] "=&r"(st1) : LY_IN : "cc");
        else if constexpr (S == 0 && V == 4) asm volatile(LRND(FV4, FS0) LRND(FV4, FS0) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [x1] "+v"(x1), [b1] "+v"(b1), [t1] "=&v"(t1), [x2] "+v"(x2), [b2] "+v"(b2), [t2] "=&v"(t2), [x3] "+v"(x3), [b3] "+v"(b3), [t3] "=&v"(t3) : LY_IN : "cc");
        else if constexpr (S == 1 && V == 4) asm volatile(LRND(FV4, FS1) LRND(FV4, FS1) : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [x1] "+v"(x1), [b1] "+v"(b1), [t1] "=&v"(t1), [x2] "+v"(x2), [b2] "+v"(b2), [t2] "=&v"(t2), [x3] "+v"(x3), [b3] "+v"(b3), [t3] "=&v"(t3), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0) : LY_IN : "cc");
    }
    if (steps & 1) {
        x0 = vmixq(_mm256_add_epi64(x0, b0));
        if (V > 1) x1 = vmixq(_mm256_add_epi64(x1, b1));
        if (V > 2) x2 = vmixq(_mm256_add_epi64(x2, b2));
        if (V > 3) x3 = vmixq(_mm256_add_epi64(x3, b3));
        if (S > 0) sx0 = mix(sx0 + sb0);
        if (S > 1) sx1 = mix(sx1 + sb1);
    }
    _mm256_store_si256((__m256i *)tx, x0);
    if (V > 1) _mm256_store_si256((__m256i *)(tx + 4), x1);
    if (V > 2) _mm256_store_si256((__m256i *)(tx + 8), x2);
    if (V > 3) _mm256_store_si256((__m256i *)(tx + 12), x3);
    for (int k = 0; k < 4 * V; ++k) VL[k].x = tx[k], VL[k].round += steps;
    if (S > 0) SL[0].x = sx0, SL[0].round += steps;
    if (S > 1) SL[1].x = sx1, SL[1].round += steps;
}
// (s, v) with a lockstep kernel; returns false if there is none
static bool run_lsy_sv(Lane *SL, int s, Lane *VL, int v, std::uint32_t steps) {
    switch (s * 8 + v) {
    case 1: run_lsy<0, 1>(SL, VL, steps); return true;
    case 2: run_lsy<0, 2>(SL, VL, steps); return true;
    case 10: run_lsy<1, 2>(SL, VL, steps); return true;
    case 3: run_lsy<0, 3>(SL, VL, steps); return true;
    case 11: run_lsy<1, 3>(SL, VL, steps); return true;
    case 19: run_lsy<2, 3>(SL, VL, steps); return true;
    case 4: run_lsy<0, 4>(SL, VL, steps); return true;
    case 12: run_lsy<1, 4>(SL, VL, steps); return true;
    }
    return false;
}
