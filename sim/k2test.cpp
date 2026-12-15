#include <immintrin.h>
#include <cstdint>
#include <cstdlib>
#include <utility>
static constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
static inline std::uint64_t mix(std::uint64_t x){x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
static inline __attribute__((always_inline)) std::uint64_t mix_shrx(std::uint64_t x, std::uint64_t c30, std::uint64_t c27, std::uint64_t c31, std::uint64_t m1, std::uint64_t m2) {
    std::uint64_t t; asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c30)); x = (x ^ t) * m1;
    asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c27)); x = (x ^ t) * m2;
    asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c31)); return x ^ t; }
__attribute__((target("avx512f,avx512dq,avx512vl"))) static inline __m256i vmixq(__m256i x) {
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 30)); x = _mm256_mullo_epi64(x, _mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL));
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 27)); x = _mm256_mullo_epi64(x, _mm256_set1_epi64x(0x94D049BB133111EBULL));
    return _mm256_xor_si256(x, _mm256_srli_epi64(x, 31)); }
template <int S, int V1, int V2>
__attribute__((target("avx512f,avx512dq,avx512vl"))) void run_g2(std::uint64_t *xs, std::uint64_t *bs, std::uint64_t *xv, std::uint32_t steps, std::uint64_t r1, std::uint64_t r2) {
    constexpr int V = V1 + V2;
    std::uint64_t x[S > 0 ? S : 1], b[S > 0 ? S : 1];
    __m256i vx[V];
    for (int i = 0; i < S; ++i) { x[i] = xs[i]; b[i] = bs[i]; }
    for (int j = 0; j < V; ++j) vx[j] = _mm256_loadu_si256((const __m256i *)(xv + 4 * j));
    __m256i B1 = _mm256_set1_epi64x((long long)(GOLDEN + r1)), B2 = _mm256_set1_epi64x((long long)(GOLDEN + r2));
    const __m256i one = _mm256_set1_epi64x(1);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = 0xBF58476D1CE4E5B9ULL, m2 = 0x94D049BB133111EBULL;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
    std::uint32_t r = 0;
    for (; r + 4 <= steps; r += 4) {
#pragma GCC unroll 4
        for (int u = 0; u < 4; ++u) {
#pragma GCC unroll 8
            for (int j = 0; j < V1; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], B1));
#pragma GCC unroll 8
            for (int j = V1; j < V; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], B2));
            B1 = _mm256_add_epi64(B1, one);
            if (V2) B2 = _mm256_add_epi64(B2, one);
#pragma GCC unroll 4
            for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + (b[i] + u), c30, c27, c31, m1, m2);
        }
#pragma GCC unroll 4
        for (int i = 0; i < S; ++i) b[i] += 4;
    }
    for (; r < steps; ++r) {
        for (int j = 0; j < V1; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], B1));
        for (int j = V1; j < V; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], B2));
        B1 = _mm256_add_epi64(B1, one); B2 = _mm256_add_epi64(B2, one);
        for (int i = 0; i < S; ++i) { x[i] = mix(x[i] + b[i]); ++b[i]; }
    }
    for (int i = 0; i < S; ++i) { xs[i] = x[i]; bs[i] = b[i]; }
    for (int j = 0; j < V; ++j) _mm256_storeu_si256((__m256i *)(xv + 4 * j), vx[j]);
}
using KF = void (*)(std::uint64_t *, std::uint64_t *, std::uint64_t *, std::uint32_t, std::uint64_t, std::uint64_t);
template <int S, int V1, int V2> static constexpr KF kf() { if constexpr (V1 + V2 <= 8) return &run_g2<S, V1, V2>; else return nullptr; }
template <int S, int V1, int... V2s> static constexpr void row(KF *t, std::integer_sequence<int, V2s...>) { ((t[V2s] = kf<S, V1, V2s>()), ...); }
template <int S, int... V1s> static constexpr void tab(KF (*t)[9], std::integer_sequence<int, V1s...>) { (row<S, V1s + 1>(t[V1s + 1], std::make_integer_sequence<int, 9>{}), ...); }
KF T2[4][9][9];
int main(int argc, char **) {
    tab<0>(T2[0], std::make_integer_sequence<int, 8>{}); tab<1>(T2[1], std::make_integer_sequence<int, 8>{});
    tab<2>(T2[2], std::make_integer_sequence<int, 8>{}); tab<3>(T2[3], std::make_integer_sequence<int, 8>{});
    std::uint64_t xs[4] = {1,2,3}, bs[4] = {GOLDEN, GOLDEN, GOLDEN}, xv[32] = {};
    T2[3][4][4](xs, bs, xv, 1000 + argc, 0, 5);
    return (int)(xs[0] & 1);
}
