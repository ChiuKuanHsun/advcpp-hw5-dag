// kb5: aligned throughput kernels with zmm vectors + MORE scalar lanes. Zen 4 runs a 512-bit op as ONE dispatched
// macro-op on two 256-bit pipe cycles, so zmm halves the dispatch slots of the vector part (9 per 8 lanes instead of 18)
// at the same FP pipe time. ymm S3V8 is both FP-pipe and dispatch bound (~36 cycles/core-round for 70 lanes); with
// zmm the freed dispatch slots can carry up to ~7 scalar lanes per thread (ALU1/2 bound: 2 imul + 3 shrx per lane).
// kb1: kernel throughput micro-benchmark on the judge (12 pinned threads, aggregate ns per chain-round).
// Compares the current S2V6 kernel (per-vector round vectors) with "aligned" kernels in which every chain of the
// call is at the same round, so one shared b counter serves all scalar and vector chains.
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
static constexpr std::uint64_t C1 = 0xBF58476D1CE4E5B9ULL, C2 = 0x94D049BB133111EBULL;
static inline std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * C1;
    x = (x ^ (x >> 27)) * C2;
    return x ^ (x >> 31);
}
static inline __attribute__((always_inline)) std::uint64_t mix_shrx(std::uint64_t x, std::uint64_t c30, std::uint64_t c27,
                                                                    std::uint64_t c31, std::uint64_t m1, std::uint64_t m2) {
    std::uint64_t t;
    asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c30));
    x = (x ^ t) * m1;
    asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c27));
    x = (x ^ t) * m2;
    asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c31));
    return x ^ t;
}
__attribute__((target("avx512f,avx512dq,avx512vl"))) static inline __m256i vmixq(__m256i x) {
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 30));
    x = _mm256_mullo_epi64(x, _mm256_set1_epi64x(C1));
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 27));
    x = _mm256_mullo_epi64(x, _mm256_set1_epi64x(C2));
    return _mm256_xor_si256(x, _mm256_srli_epi64(x, 31));
}
__attribute__((target("avx512f,avx512dq"))) static inline __m512i vmix8(__m512i x) {
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 30));
    x = _mm512_mullo_epi64(x, _mm512_set1_epi64(C1));
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27));
    x = _mm512_mullo_epi64(x, _mm512_set1_epi64(C2));
    return _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
}

// ---- current kernel (copy of v51 run_mixedq): per-vector b vectors, per-scalar b ----
template <int S, int V>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static std::uint64_t k_cur(std::uint32_t steps, std::uint64_t seed) {
    std::uint64_t x[S > 0 ? S : 1], b[S > 0 ? S : 1];
    __m256i vx[V], vb[V];
    for (int i = 0; i < S; ++i) { x[i] = mix(seed + i); b[i] = GOLDEN + i * 7; }
    for (int j = 0; j < V; ++j) { vx[j] = _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)); vb[j] = _mm256_set_epi64x(GOLDEN + 1 + j, GOLDEN + 5, GOLDEN + 9 * j, GOLDEN); }
    const __m256i one = _mm256_set1_epi64x(1);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
#define STEP(r)                                                                                                            \
    do {                                                                                                                   \
        _Pragma("GCC unroll 8") for (int j = 0; j < V; ++j) {                                                              \
            vx[j] = vmixq(_mm256_add_epi64(vx[j], vb[j]));                                                                 \
            vb[j] = _mm256_add_epi64(vb[j], one);                                                                          \
        }                                                                                                                  \
        _Pragma("GCC unroll 4") for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + b[i] + (r), c30, c27, c31, m1, m2); \
    } while (0)
    std::uint32_t r = 0;
    for (; r + 1 < steps; r += 2) { STEP(r); STEP(r + 1); }
#undef STEP
    std::uint64_t s = 0;
    alignas(32) std::uint64_t t[4];
    for (int i = 0; i < S; ++i) s += x[i];
    for (int j = 0; j < V; ++j) { _mm256_store_si256((__m256i *)t, vx[j]); s += t[0] + t[1] + t[2] + t[3]; }
    return s;
}

// ---- aligned kernel: all chains at the same round; one shared counter (vector + scalar) ----
template <int S, int V, int U>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static std::uint64_t k_al(std::uint32_t steps, std::uint64_t seed) {
    std::uint64_t x[S > 0 ? S : 1];
    __m256i vx[V];
    for (int i = 0; i < S; ++i) x[i] = mix(seed + i);
    for (int j = 0; j < V; ++j) vx[j] = _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j));
    std::uint64_t B = GOLDEN + 3;
    __m256i vB = _mm256_set1_epi64x(B);
    const __m256i one = _mm256_set1_epi64x(1);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
    for (std::uint32_t r = 0; r + U <= steps; r += U) {
#pragma GCC unroll 8
        for (int u = 0; u < U; ++u) {
#pragma GCC unroll 8
            for (int j = 0; j < V; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], vB));
            vB = _mm256_add_epi64(vB, one);
#pragma GCC unroll 4
            for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + (B + u), c30, c27, c31, m1, m2);
        }
        B += U;
    }
    std::uint64_t s = 0;
    alignas(32) std::uint64_t t[4];
    for (int i = 0; i < S; ++i) s += x[i];
    for (int j = 0; j < V; ++j) { _mm256_store_si256((__m256i *)t, vx[j]); s += t[0] + t[1] + t[2] + t[3]; }
    return s;
}

// ---- aligned zmm kernel ----
template <int S, int V, int U>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static std::uint64_t k_alz(std::uint32_t steps, std::uint64_t seed) {
    std::uint64_t x[S > 0 ? S : 1];
    __m512i vx[V];
    for (int i = 0; i < S; ++i) x[i] = mix(seed + i);
    for (int j = 0; j < V; ++j) vx[j] = _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j));
    std::uint64_t B = GOLDEN + 3;
    __m512i vB = _mm512_set1_epi64(B);
    const __m512i one = _mm512_set1_epi64(1);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
    for (std::uint32_t r = 0; r + U <= steps; r += U) {
#pragma GCC unroll 8
        for (int u = 0; u < U; ++u) {
#pragma GCC unroll 8
            for (int j = 0; j < V; ++j) vx[j] = vmix8(_mm512_add_epi64(vx[j], vB));
            vB = _mm512_add_epi64(vB, one);
#pragma GCC unroll 4
            for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + (B + u), c30, c27, c31, m1, m2);
        }
        B += U;
    }
    std::uint64_t s = 0;
    alignas(64) std::uint64_t t[8];
    for (int i = 0; i < S; ++i) s += x[i];
    for (int j = 0; j < V; ++j) { _mm512_store_si512(t, vx[j]); for (int k = 0; k < 8; ++k) s += t[k]; }
    return s;
}


// ---- current vectors (per-vector b) + scalar lanes via per-lane base and immediate offsets, unroll U ----
template <int S, int V, int U>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static std::uint64_t k_curL(std::uint32_t steps, std::uint64_t seed) {
    std::uint64_t x[S > 0 ? S : 1], b[S > 0 ? S : 1];
    __m256i vx[V], vb[V];
    for (int i = 0; i < S; ++i) { x[i] = mix(seed + i); b[i] = GOLDEN + i * 7; }
    for (int j = 0; j < V; ++j) { vx[j] = _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)); vb[j] = _mm256_set_epi64x(GOLDEN + 1 + j, GOLDEN + 5, GOLDEN + 9 * j, GOLDEN); }
    const __m256i one = _mm256_set1_epi64x(1);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
    for (std::uint32_t r = 0; r + U <= steps; r += U) {
#pragma GCC unroll 8
        for (int u = 0; u < U; ++u) {
#pragma GCC unroll 8
            for (int j = 0; j < V; ++j) { vx[j] = vmixq(_mm256_add_epi64(vx[j], vb[j])); vb[j] = _mm256_add_epi64(vb[j], one); }
#pragma GCC unroll 4
            for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + (b[i] + u), c30, c27, c31, m1, m2);
        }
#pragma GCC unroll 4
        for (int i = 0; i < S; ++i) b[i] += U;
    }
    std::uint64_t s = 0;
    alignas(32) std::uint64_t t[4];
    for (int i = 0; i < S; ++i) s += x[i];
    for (int j = 0; j < V; ++j) { _mm256_store_si256((__m256i *)t, vx[j]); s += t[0] + t[1] + t[2] + t[3]; }
    return s;
}
// ---- G phase groups: vector j uses counter vb[j % G] ----
template <int S, int V, int G, int U>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static std::uint64_t k_grp(std::uint32_t steps, std::uint64_t seed) {
    std::uint64_t x[S > 0 ? S : 1], b[S > 0 ? S : 1];
    __m256i vx[V], vb[G];
    for (int i = 0; i < S; ++i) { x[i] = mix(seed + i); b[i] = GOLDEN + i * 7; }
    for (int j = 0; j < V; ++j) vx[j] = _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j));
    for (int g = 0; g < G; ++g) vb[g] = _mm256_set1_epi64x(GOLDEN + 11 * g);
    const __m256i one = _mm256_set1_epi64x(1);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
    for (std::uint32_t r = 0; r + U <= steps; r += U) {
#pragma GCC unroll 8
        for (int u = 0; u < U; ++u) {
#pragma GCC unroll 8
            for (int j = 0; j < V; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], vb[j % G]));
#pragma GCC unroll 8
            for (int g = 0; g < G; ++g) vb[g] = _mm256_add_epi64(vb[g], one);
#pragma GCC unroll 4
            for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + (b[i] + u), c30, c27, c31, m1, m2);
        }
#pragma GCC unroll 4
        for (int i = 0; i < S; ++i) b[i] += U;
    }
    std::uint64_t s = 0;
    alignas(32) std::uint64_t t[4];
    for (int i = 0; i < S; ++i) s += x[i];
    for (int j = 0; j < V; ++j) { _mm256_store_si256((__m256i *)t, vx[j]); s += t[0] + t[1] + t[2] + t[3]; }
    return s;
}
#define R_xz34 "vpaddq %%zmm8, %%zmm0, %%zmm0\n\tadd %%rdx, %%r8\n\tvpaddq %%zmm8, %%zmm1, %%zmm1\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%zmm8, %%zmm2, %%zmm2\n\txor %%rax, %%r8\n\tvpaddq %%zmm8, %%zmm3, %%zmm3\n\timul 288(%%rdi), %%r8\n\tvpaddq %%zmm11, %%zmm8, %%zmm8\n\tvpsrlq $30, %%zmm0, %%zmm4\n\tshrx %%rbx, %%r8, %%rax\n\tvpsrlq $30, %%zmm1, %%zmm5\n\txor %%rax, %%r8\n\tvpsrlq $30, %%zmm2, %%zmm6\n\timul 296(%%rdi), %%r8\n\tvpsrlq $30, %%zmm3, %%zmm7\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tshrx %%r15, %%r8, %%rax\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\txor %%rax, %%r8\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tadd %%rdx, %%r9\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tvpmullq %%zmm9, %%zmm0, %%zmm0\n\tshrx %%rsi, %%r9, %%rax\n\tvpmullq %%zmm9, %%zmm1, %%zmm1\n\txor %%rax, %%r9\n\tvpmullq %%zmm9, %%zmm2, %%zmm2\n\timul 288(%%rdi), %%r9\n\tvpmullq %%zmm9, %%zmm3, %%zmm3\n\tvpsrlq $27, %%zmm0, %%zmm4\n\tshrx %%rbx, %%r9, %%rax\n\tvpsrlq $27, %%zmm1, %%zmm5\n\txor %%rax, %%r9\n\tvpsrlq $27, %%zmm2, %%zmm6\n\timul 296(%%rdi), %%r9\n\tvpsrlq $27, %%zmm3, %%zmm7\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tshrx %%r15, %%r9, %%rax\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\txor %%rax, %%r9\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tadd %%rdx, %%r10\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tvpmullq %%zmm10, %%zmm0, %%zmm0\n\tshrx %%rsi, %%r10, %%rax\n\tvpmullq %%zmm10, %%zmm1, %%zmm1\n\txor %%rax, %%r10\n\tvpmullq %%zmm10, %%zmm2, %%zmm2\n\timul 288(%%rdi), %%r10\n\tvpmullq %%zmm10, %%zmm3, %%zmm3\n\tvpsrlq $31, %%zmm0, %%zmm4\n\tshrx %%rbx, %%r10, %%rax\n\tvpsrlq $31, %%zmm1, %%zmm5\n\txor %%rax, %%r10\n\tvpsrlq $31, %%zmm2, %%zmm6\n\timul 296(%%rdi), %%r10\n\tvpsrlq $31, %%zmm3, %%zmm7\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tshrx %%r15, %%r10, %%rax\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\txor %%rax, %%r10\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tadd $1, %%rdx\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz34(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 3 + 4];
    for (int j = 0; j < 4; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 3; ++i) c[32 + i] = mix(seed + i);
    c[35] = GOLDEN + 3; c[36] = C1; c[37] = C2; c[38] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tvmovdqu64 192(%%rdi), %%zmm3\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tvpbroadcastq 280(%%rdi), %%zmm8\n\tvpbroadcastq 288(%%rdi), %%zmm9\n\tvpbroadcastq 296(%%rdi), %%zmm10\n\tvpbroadcastq 304(%%rdi), %%zmm11\n\tmov 280(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz34 R_xz34 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tvmovdqu64 %%zmm3, 192(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
    std::uint64_t s = 0;
    for (int k = 0; k < 35; ++k) s += c[k];
    return s;
}
#define R_xz54 "vpaddq %%zmm8, %%zmm0, %%zmm0\n\tadd %%rdx, %%r8\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%zmm8, %%zmm1, %%zmm1\n\txor %%rax, %%r8\n\tvpaddq %%zmm8, %%zmm2, %%zmm2\n\timul 304(%%rdi), %%r8\n\tvpaddq %%zmm8, %%zmm3, %%zmm3\n\tshrx %%rbx, %%r8, %%rax\n\tvpaddq %%zmm11, %%zmm8, %%zmm8\n\txor %%rax, %%r8\n\timul 312(%%rdi), %%r8\n\tvpsrlq $30, %%zmm0, %%zmm4\n\tshrx %%r15, %%r8, %%rax\n\tvpsrlq $30, %%zmm1, %%zmm5\n\txor %%rax, %%r8\n\tvpsrlq $30, %%zmm2, %%zmm6\n\tadd %%rdx, %%r9\n\tvpsrlq $30, %%zmm3, %%zmm7\n\tshrx %%rsi, %%r9, %%rax\n\txor %%rax, %%r9\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\timul 304(%%rdi), %%r9\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\tshrx %%rbx, %%r9, %%rax\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r9\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\timul 312(%%rdi), %%r9\n\tshrx %%r15, %%r9, %%rax\n\tvpmullq %%zmm9, %%zmm0, %%zmm0\n\txor %%rax, %%r9\n\tvpmullq %%zmm9, %%zmm1, %%zmm1\n\tadd %%rdx, %%r10\n\tvpmullq %%zmm9, %%zmm2, %%zmm2\n\tshrx %%rsi, %%r10, %%rax\n\tvpmullq %%zmm9, %%zmm3, %%zmm3\n\txor %%rax, %%r10\n\timul 304(%%rdi), %%r10\n\tvpsrlq $27, %%zmm0, %%zmm4\n\tshrx %%rbx, %%r10, %%rax\n\tvpsrlq $27, %%zmm1, %%zmm5\n\txor %%rax, %%r10\n\tvpsrlq $27, %%zmm2, %%zmm6\n\timul 312(%%rdi), %%r10\n\tvpsrlq $27, %%zmm3, %%zmm7\n\tshrx %%r15, %%r10, %%rax\n\txor %%rax, %%r10\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tadd %%rdx, %%r11\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\tshrx %%rsi, %%r11, %%rax\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r11\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\timul 304(%%rdi), %%r11\n\tshrx %%rbx, %%r11, %%rax\n\tvpmullq %%zmm10, %%zmm0, %%zmm0\n\txor %%rax, %%r11\n\tvpmullq %%zmm10, %%zmm1, %%zmm1\n\timul 312(%%rdi), %%r11\n\tvpmullq %%zmm10, %%zmm2, %%zmm2\n\tshrx %%r15, %%r11, %%rax\n\tvpmullq %%zmm10, %%zmm3, %%zmm3\n\txor %%rax, %%r11\n\tadd %%rdx, %%r12\n\tvpsrlq $31, %%zmm0, %%zmm4\n\tshrx %%rsi, %%r12, %%rax\n\tvpsrlq $31, %%zmm1, %%zmm5\n\txor %%rax, %%r12\n\tvpsrlq $31, %%zmm2, %%zmm6\n\timul 304(%%rdi), %%r12\n\tvpsrlq $31, %%zmm3, %%zmm7\n\tshrx %%rbx, %%r12, %%rax\n\txor %%rax, %%r12\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\timul 312(%%rdi), %%r12\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\tshrx %%r15, %%r12, %%rax\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r12\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tadd $1, %%rdx\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz54(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 5 + 4];
    for (int j = 0; j < 4; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 5; ++i) c[32 + i] = mix(seed + i);
    c[37] = GOLDEN + 3; c[38] = C1; c[39] = C2; c[40] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tvmovdqu64 192(%%rdi), %%zmm3\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tmov 280(%%rdi), %%r11\n\tmov 288(%%rdi), %%r12\n\tvpbroadcastq 296(%%rdi), %%zmm8\n\tvpbroadcastq 304(%%rdi), %%zmm9\n\tvpbroadcastq 312(%%rdi), %%zmm10\n\tvpbroadcastq 320(%%rdi), %%zmm11\n\tmov 296(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz54 R_xz54 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tvmovdqu64 %%zmm3, 192(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tmov %%r11, 280(%%rdi)\n\tmov %%r12, 288(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
    std::uint64_t s = 0;
    for (int k = 0; k < 37; ++k) s += c[k];
    return s;
}
#define R_xz64 "vpaddq %%zmm8, %%zmm0, %%zmm0\n\tadd %%rdx, %%r8\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%zmm8, %%zmm1, %%zmm1\n\txor %%rax, %%r8\n\tvpaddq %%zmm8, %%zmm2, %%zmm2\n\timul 312(%%rdi), %%r8\n\tshrx %%rbx, %%r8, %%rax\n\tvpaddq %%zmm8, %%zmm3, %%zmm3\n\txor %%rax, %%r8\n\tvpaddq %%zmm11, %%zmm8, %%zmm8\n\timul 320(%%rdi), %%r8\n\tshrx %%r15, %%r8, %%rax\n\tvpsrlq $30, %%zmm0, %%zmm4\n\txor %%rax, %%r8\n\tvpsrlq $30, %%zmm1, %%zmm5\n\tadd %%rdx, %%r9\n\tshrx %%rsi, %%r9, %%rax\n\tvpsrlq $30, %%zmm2, %%zmm6\n\txor %%rax, %%r9\n\tvpsrlq $30, %%zmm3, %%zmm7\n\timul 312(%%rdi), %%r9\n\tshrx %%rbx, %%r9, %%rax\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\txor %%rax, %%r9\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\timul 320(%%rdi), %%r9\n\tshrx %%r15, %%r9, %%rax\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r9\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tadd %%rdx, %%r10\n\tshrx %%rsi, %%r10, %%rax\n\tvpmullq %%zmm9, %%zmm0, %%zmm0\n\txor %%rax, %%r10\n\tvpmullq %%zmm9, %%zmm1, %%zmm1\n\timul 312(%%rdi), %%r10\n\tshrx %%rbx, %%r10, %%rax\n\tvpmullq %%zmm9, %%zmm2, %%zmm2\n\txor %%rax, %%r10\n\tvpmullq %%zmm9, %%zmm3, %%zmm3\n\timul 320(%%rdi), %%r10\n\tshrx %%r15, %%r10, %%rax\n\tvpsrlq $27, %%zmm0, %%zmm4\n\txor %%rax, %%r10\n\tvpsrlq $27, %%zmm1, %%zmm5\n\tadd %%rdx, %%r11\n\tshrx %%rsi, %%r11, %%rax\n\tvpsrlq $27, %%zmm2, %%zmm6\n\txor %%rax, %%r11\n\tvpsrlq $27, %%zmm3, %%zmm7\n\timul 312(%%rdi), %%r11\n\tshrx %%rbx, %%r11, %%rax\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\txor %%rax, %%r11\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\timul 320(%%rdi), %%r11\n\tshrx %%r15, %%r11, %%rax\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r11\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tadd %%rdx, %%r12\n\tshrx %%rsi, %%r12, %%rax\n\tvpmullq %%zmm10, %%zmm0, %%zmm0\n\txor %%rax, %%r12\n\tvpmullq %%zmm10, %%zmm1, %%zmm1\n\timul 312(%%rdi), %%r12\n\tshrx %%rbx, %%r12, %%rax\n\tvpmullq %%zmm10, %%zmm2, %%zmm2\n\txor %%rax, %%r12\n\tvpmullq %%zmm10, %%zmm3, %%zmm3\n\timul 320(%%rdi), %%r12\n\tshrx %%r15, %%r12, %%rax\n\tvpsrlq $31, %%zmm0, %%zmm4\n\txor %%rax, %%r12\n\tvpsrlq $31, %%zmm1, %%zmm5\n\tadd %%rdx, %%r13\n\tshrx %%rsi, %%r13, %%rax\n\tvpsrlq $31, %%zmm2, %%zmm6\n\txor %%rax, %%r13\n\tvpsrlq $31, %%zmm3, %%zmm7\n\timul 312(%%rdi), %%r13\n\tshrx %%rbx, %%r13, %%rax\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\txor %%rax, %%r13\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\timul 320(%%rdi), %%r13\n\tshrx %%r15, %%r13, %%rax\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r13\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tadd $1, %%rdx\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz64(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 6 + 4];
    for (int j = 0; j < 4; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 6; ++i) c[32 + i] = mix(seed + i);
    c[38] = GOLDEN + 3; c[39] = C1; c[40] = C2; c[41] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tvmovdqu64 192(%%rdi), %%zmm3\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tmov 280(%%rdi), %%r11\n\tmov 288(%%rdi), %%r12\n\tmov 296(%%rdi), %%r13\n\tvpbroadcastq 304(%%rdi), %%zmm8\n\tvpbroadcastq 312(%%rdi), %%zmm9\n\tvpbroadcastq 320(%%rdi), %%zmm10\n\tvpbroadcastq 328(%%rdi), %%zmm11\n\tmov 304(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz64 R_xz64 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tvmovdqu64 %%zmm3, 192(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tmov %%r11, 280(%%rdi)\n\tmov %%r12, 288(%%rdi)\n\tmov %%r13, 296(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "r13", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
    std::uint64_t s = 0;
    for (int k = 0; k < 38; ++k) s += c[k];
    return s;
}
#define R_xz74 "vpaddq %%zmm8, %%zmm0, %%zmm0\n\tadd %%rdx, %%r8\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%zmm8, %%zmm1, %%zmm1\n\txor %%rax, %%r8\n\timul 320(%%rdi), %%r8\n\tvpaddq %%zmm8, %%zmm2, %%zmm2\n\tshrx %%rbx, %%r8, %%rax\n\txor %%rax, %%r8\n\tvpaddq %%zmm8, %%zmm3, %%zmm3\n\timul 328(%%rdi), %%r8\n\tvpaddq %%zmm11, %%zmm8, %%zmm8\n\tshrx %%r15, %%r8, %%rax\n\txor %%rax, %%r8\n\tvpsrlq $30, %%zmm0, %%zmm4\n\tadd %%rdx, %%r9\n\tshrx %%rsi, %%r9, %%rax\n\tvpsrlq $30, %%zmm1, %%zmm5\n\txor %%rax, %%r9\n\timul 320(%%rdi), %%r9\n\tvpsrlq $30, %%zmm2, %%zmm6\n\tshrx %%rbx, %%r9, %%rax\n\tvpsrlq $30, %%zmm3, %%zmm7\n\txor %%rax, %%r9\n\timul 328(%%rdi), %%r9\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tshrx %%r15, %%r9, %%rax\n\txor %%rax, %%r9\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\tadd %%rdx, %%r10\n\tshrx %%rsi, %%r10, %%rax\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r10\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\timul 320(%%rdi), %%r10\n\tshrx %%rbx, %%r10, %%rax\n\tvpmullq %%zmm9, %%zmm0, %%zmm0\n\txor %%rax, %%r10\n\timul 328(%%rdi), %%r10\n\tvpmullq %%zmm9, %%zmm1, %%zmm1\n\tshrx %%r15, %%r10, %%rax\n\tvpmullq %%zmm9, %%zmm2, %%zmm2\n\txor %%rax, %%r10\n\tadd %%rdx, %%r11\n\tvpmullq %%zmm9, %%zmm3, %%zmm3\n\tshrx %%rsi, %%r11, %%rax\n\txor %%rax, %%r11\n\tvpsrlq $27, %%zmm0, %%zmm4\n\timul 320(%%rdi), %%r11\n\tshrx %%rbx, %%r11, %%rax\n\tvpsrlq $27, %%zmm1, %%zmm5\n\txor %%rax, %%r11\n\tvpsrlq $27, %%zmm2, %%zmm6\n\timul 328(%%rdi), %%r11\n\tshrx %%r15, %%r11, %%rax\n\tvpsrlq $27, %%zmm3, %%zmm7\n\txor %%rax, %%r11\n\tadd %%rdx, %%r12\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tshrx %%rsi, %%r12, %%rax\n\txor %%rax, %%r12\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\timul 320(%%rdi), %%r12\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tshrx %%rbx, %%r12, %%rax\n\txor %%rax, %%r12\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\timul 328(%%rdi), %%r12\n\tshrx %%r15, %%r12, %%rax\n\tvpmullq %%zmm10, %%zmm0, %%zmm0\n\txor %%rax, %%r12\n\tvpmullq %%zmm10, %%zmm1, %%zmm1\n\tadd %%rdx, %%r13\n\tshrx %%rsi, %%r13, %%rax\n\tvpmullq %%zmm10, %%zmm2, %%zmm2\n\txor %%rax, %%r13\n\timul 320(%%rdi), %%r13\n\tvpmullq %%zmm10, %%zmm3, %%zmm3\n\tshrx %%rbx, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpsrlq $31, %%zmm0, %%zmm4\n\timul 328(%%rdi), %%r13\n\tvpsrlq $31, %%zmm1, %%zmm5\n\tshrx %%r15, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpsrlq $31, %%zmm2, %%zmm6\n\tadd %%rdx, %%r14\n\tshrx %%rsi, %%r14, %%rax\n\tvpsrlq $31, %%zmm3, %%zmm7\n\txor %%rax, %%r14\n\timul 320(%%rdi), %%r14\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tshrx %%rbx, %%r14, %%rax\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\txor %%rax, %%r14\n\timul 328(%%rdi), %%r14\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tshrx %%r15, %%r14, %%rax\n\txor %%rax, %%r14\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tadd $1, %%rdx\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz74(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 7 + 4];
    for (int j = 0; j < 4; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 7; ++i) c[32 + i] = mix(seed + i);
    c[39] = GOLDEN + 3; c[40] = C1; c[41] = C2; c[42] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tvmovdqu64 192(%%rdi), %%zmm3\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tmov 280(%%rdi), %%r11\n\tmov 288(%%rdi), %%r12\n\tmov 296(%%rdi), %%r13\n\tmov 304(%%rdi), %%r14\n\tvpbroadcastq 312(%%rdi), %%zmm8\n\tvpbroadcastq 320(%%rdi), %%zmm9\n\tvpbroadcastq 328(%%rdi), %%zmm10\n\tvpbroadcastq 336(%%rdi), %%zmm11\n\tmov 312(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz74 R_xz74 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tvmovdqu64 %%zmm3, 192(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tmov %%r11, 280(%%rdi)\n\tmov %%r12, 288(%%rdi)\n\tmov %%r13, 296(%%rdi)\n\tmov %%r14, 304(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
    std::uint64_t s = 0;
    for (int k = 0; k < 39; ++k) s += c[k];
    return s;
}
#define R_xz74b "vpaddq %%zmm8, %%zmm0, %%zmm0\n\tvpaddq %%zmm8, %%zmm1, %%zmm1\n\tvpaddq %%zmm8, %%zmm2, %%zmm2\n\tvpaddq %%zmm8, %%zmm3, %%zmm3\n\tvpaddq %%zmm11, %%zmm8, %%zmm8\n\tvpsrlq $30, %%zmm0, %%zmm4\n\tvpsrlq $30, %%zmm1, %%zmm5\n\tvpsrlq $30, %%zmm2, %%zmm6\n\tvpsrlq $30, %%zmm3, %%zmm7\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tvpmullq %%zmm9, %%zmm0, %%zmm0\n\tvpmullq %%zmm9, %%zmm1, %%zmm1\n\tvpmullq %%zmm9, %%zmm2, %%zmm2\n\tvpmullq %%zmm9, %%zmm3, %%zmm3\n\tvpsrlq $27, %%zmm0, %%zmm4\n\tvpsrlq $27, %%zmm1, %%zmm5\n\tvpsrlq $27, %%zmm2, %%zmm6\n\tvpsrlq $27, %%zmm3, %%zmm7\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tvpmullq %%zmm10, %%zmm0, %%zmm0\n\tvpmullq %%zmm10, %%zmm1, %%zmm1\n\tvpmullq %%zmm10, %%zmm2, %%zmm2\n\tvpmullq %%zmm10, %%zmm3, %%zmm3\n\tvpsrlq $31, %%zmm0, %%zmm4\n\tvpsrlq $31, %%zmm1, %%zmm5\n\tvpsrlq $31, %%zmm2, %%zmm6\n\tvpsrlq $31, %%zmm3, %%zmm7\n\tvpxorq %%zmm4, %%zmm0, %%zmm0\n\tvpxorq %%zmm5, %%zmm1, %%zmm1\n\tvpxorq %%zmm6, %%zmm2, %%zmm2\n\tvpxorq %%zmm7, %%zmm3, %%zmm3\n\tadd %%rdx, %%r8\n\tshrx %%rsi, %%r8, %%rax\n\txor %%rax, %%r8\n\timul 320(%%rdi), %%r8\n\tshrx %%rbx, %%r8, %%rax\n\txor %%rax, %%r8\n\timul 328(%%rdi), %%r8\n\tshrx %%r15, %%r8, %%rax\n\txor %%rax, %%r8\n\tadd %%rdx, %%r9\n\tshrx %%rsi, %%r9, %%rax\n\txor %%rax, %%r9\n\timul 320(%%rdi), %%r9\n\tshrx %%rbx, %%r9, %%rax\n\txor %%rax, %%r9\n\timul 328(%%rdi), %%r9\n\tshrx %%r15, %%r9, %%rax\n\txor %%rax, %%r9\n\tadd %%rdx, %%r10\n\tshrx %%rsi, %%r10, %%rax\n\txor %%rax, %%r10\n\timul 320(%%rdi), %%r10\n\tshrx %%rbx, %%r10, %%rax\n\txor %%rax, %%r10\n\timul 328(%%rdi), %%r10\n\tshrx %%r15, %%r10, %%rax\n\txor %%rax, %%r10\n\tadd %%rdx, %%r11\n\tshrx %%rsi, %%r11, %%rax\n\txor %%rax, %%r11\n\timul 320(%%rdi), %%r11\n\tshrx %%rbx, %%r11, %%rax\n\txor %%rax, %%r11\n\timul 328(%%rdi), %%r11\n\tshrx %%r15, %%r11, %%rax\n\txor %%rax, %%r11\n\tadd %%rdx, %%r12\n\tshrx %%rsi, %%r12, %%rax\n\txor %%rax, %%r12\n\timul 320(%%rdi), %%r12\n\tshrx %%rbx, %%r12, %%rax\n\txor %%rax, %%r12\n\timul 328(%%rdi), %%r12\n\tshrx %%r15, %%r12, %%rax\n\txor %%rax, %%r12\n\tadd %%rdx, %%r13\n\tshrx %%rsi, %%r13, %%rax\n\txor %%rax, %%r13\n\timul 320(%%rdi), %%r13\n\tshrx %%rbx, %%r13, %%rax\n\txor %%rax, %%r13\n\timul 328(%%rdi), %%r13\n\tshrx %%r15, %%r13, %%rax\n\txor %%rax, %%r13\n\tadd %%rdx, %%r14\n\tshrx %%rsi, %%r14, %%rax\n\txor %%rax, %%r14\n\timul 320(%%rdi), %%r14\n\tshrx %%rbx, %%r14, %%rax\n\txor %%rax, %%r14\n\timul 328(%%rdi), %%r14\n\tshrx %%r15, %%r14, %%rax\n\txor %%rax, %%r14\n\tadd $1, %%rdx\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz74b(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 7 + 4];
    for (int j = 0; j < 4; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 7; ++i) c[32 + i] = mix(seed + i);
    c[39] = GOLDEN + 3; c[40] = C1; c[41] = C2; c[42] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tvmovdqu64 192(%%rdi), %%zmm3\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tmov 280(%%rdi), %%r11\n\tmov 288(%%rdi), %%r12\n\tmov 296(%%rdi), %%r13\n\tmov 304(%%rdi), %%r14\n\tvpbroadcastq 312(%%rdi), %%zmm8\n\tvpbroadcastq 320(%%rdi), %%zmm9\n\tvpbroadcastq 328(%%rdi), %%zmm10\n\tvpbroadcastq 336(%%rdi), %%zmm11\n\tmov 312(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz74b R_xz74b "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tvmovdqu64 %%zmm3, 192(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tmov %%r11, 280(%%rdi)\n\tmov %%r12, 288(%%rdi)\n\tmov %%r13, 296(%%rdi)\n\tmov %%r14, 304(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11");
    std::uint64_t s = 0;
    for (int k = 0; k < 39; ++k) s += c[k];
    return s;
}
#define R_xz75 "vpaddq %%zmm10, %%zmm0, %%zmm0\n\tadd %%rdx, %%r8\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%zmm10, %%zmm1, %%zmm1\n\txor %%rax, %%r8\n\tvpaddq %%zmm10, %%zmm2, %%zmm2\n\timul 384(%%rdi), %%r8\n\tshrx %%rbx, %%r8, %%rax\n\tvpaddq %%zmm10, %%zmm3, %%zmm3\n\txor %%rax, %%r8\n\tvpaddq %%zmm10, %%zmm4, %%zmm4\n\timul 392(%%rdi), %%r8\n\tvpaddq %%zmm13, %%zmm10, %%zmm10\n\tshrx %%r15, %%r8, %%rax\n\txor %%rax, %%r8\n\tvpsrlq $30, %%zmm0, %%zmm5\n\tadd %%rdx, %%r9\n\tvpsrlq $30, %%zmm1, %%zmm6\n\tshrx %%rsi, %%r9, %%rax\n\txor %%rax, %%r9\n\tvpsrlq $30, %%zmm2, %%zmm7\n\timul 384(%%rdi), %%r9\n\tvpsrlq $30, %%zmm3, %%zmm8\n\tshrx %%rbx, %%r9, %%rax\n\tvpsrlq $30, %%zmm4, %%zmm9\n\txor %%rax, %%r9\n\timul 392(%%rdi), %%r9\n\tvpxorq %%zmm5, %%zmm0, %%zmm0\n\tshrx %%r15, %%r9, %%rax\n\tvpxorq %%zmm6, %%zmm1, %%zmm1\n\txor %%rax, %%r9\n\tadd %%rdx, %%r10\n\tvpxorq %%zmm7, %%zmm2, %%zmm2\n\tshrx %%rsi, %%r10, %%rax\n\tvpxorq %%zmm8, %%zmm3, %%zmm3\n\txor %%rax, %%r10\n\tvpxorq %%zmm9, %%zmm4, %%zmm4\n\timul 384(%%rdi), %%r10\n\tshrx %%rbx, %%r10, %%rax\n\tvpmullq %%zmm11, %%zmm0, %%zmm0\n\txor %%rax, %%r10\n\tvpmullq %%zmm11, %%zmm1, %%zmm1\n\timul 392(%%rdi), %%r10\n\tshrx %%r15, %%r10, %%rax\n\tvpmullq %%zmm11, %%zmm2, %%zmm2\n\txor %%rax, %%r10\n\tvpmullq %%zmm11, %%zmm3, %%zmm3\n\tadd %%rdx, %%r11\n\tvpmullq %%zmm11, %%zmm4, %%zmm4\n\tshrx %%rsi, %%r11, %%rax\n\txor %%rax, %%r11\n\tvpsrlq $27, %%zmm0, %%zmm5\n\timul 384(%%rdi), %%r11\n\tvpsrlq $27, %%zmm1, %%zmm6\n\tshrx %%rbx, %%r11, %%rax\n\tvpsrlq $27, %%zmm2, %%zmm7\n\txor %%rax, %%r11\n\timul 392(%%rdi), %%r11\n\tvpsrlq $27, %%zmm3, %%zmm8\n\tshrx %%r15, %%r11, %%rax\n\tvpsrlq $27, %%zmm4, %%zmm9\n\txor %%rax, %%r11\n\tadd %%rdx, %%r12\n\tvpxorq %%zmm5, %%zmm0, %%zmm0\n\tshrx %%rsi, %%r12, %%rax\n\tvpxorq %%zmm6, %%zmm1, %%zmm1\n\txor %%rax, %%r12\n\tvpxorq %%zmm7, %%zmm2, %%zmm2\n\timul 384(%%rdi), %%r12\n\tshrx %%rbx, %%r12, %%rax\n\tvpxorq %%zmm8, %%zmm3, %%zmm3\n\txor %%rax, %%r12\n\tvpxorq %%zmm9, %%zmm4, %%zmm4\n\timul 392(%%rdi), %%r12\n\tshrx %%r15, %%r12, %%rax\n\tvpmullq %%zmm12, %%zmm0, %%zmm0\n\txor %%rax, %%r12\n\tvpmullq %%zmm12, %%zmm1, %%zmm1\n\tadd %%rdx, %%r13\n\tvpmullq %%zmm12, %%zmm2, %%zmm2\n\tshrx %%rsi, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpmullq %%zmm12, %%zmm3, %%zmm3\n\timul 384(%%rdi), %%r13\n\tvpmullq %%zmm12, %%zmm4, %%zmm4\n\tshrx %%rbx, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpsrlq $31, %%zmm0, %%zmm5\n\timul 392(%%rdi), %%r13\n\tvpsrlq $31, %%zmm1, %%zmm6\n\tshrx %%r15, %%r13, %%rax\n\tvpsrlq $31, %%zmm2, %%zmm7\n\txor %%rax, %%r13\n\tadd %%rdx, %%r14\n\tvpsrlq $31, %%zmm3, %%zmm8\n\tshrx %%rsi, %%r14, %%rax\n\tvpsrlq $31, %%zmm4, %%zmm9\n\txor %%rax, %%r14\n\timul 384(%%rdi), %%r14\n\tvpxorq %%zmm5, %%zmm0, %%zmm0\n\tshrx %%rbx, %%r14, %%rax\n\tvpxorq %%zmm6, %%zmm1, %%zmm1\n\txor %%rax, %%r14\n\tvpxorq %%zmm7, %%zmm2, %%zmm2\n\timul 392(%%rdi), %%r14\n\tshrx %%r15, %%r14, %%rax\n\tvpxorq %%zmm8, %%zmm3, %%zmm3\n\txor %%rax, %%r14\n\tvpxorq %%zmm9, %%zmm4, %%zmm4\n\tadd $1, %%rdx\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz75(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[40 + 7 + 4];
    for (int j = 0; j < 5; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 7; ++i) c[40 + i] = mix(seed + i);
    c[47] = GOLDEN + 3; c[48] = C1; c[49] = C2; c[50] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tvmovdqu64 192(%%rdi), %%zmm3\n\tvmovdqu64 256(%%rdi), %%zmm4\n\tmov 320(%%rdi), %%r8\n\tmov 328(%%rdi), %%r9\n\tmov 336(%%rdi), %%r10\n\tmov 344(%%rdi), %%r11\n\tmov 352(%%rdi), %%r12\n\tmov 360(%%rdi), %%r13\n\tmov 368(%%rdi), %%r14\n\tvpbroadcastq 376(%%rdi), %%zmm10\n\tvpbroadcastq 384(%%rdi), %%zmm11\n\tvpbroadcastq 392(%%rdi), %%zmm12\n\tvpbroadcastq 400(%%rdi), %%zmm13\n\tmov 376(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz75 R_xz75 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tvmovdqu64 %%zmm3, 192(%%rdi)\n\tvmovdqu64 %%zmm4, 256(%%rdi)\n\tmov %%r8, 320(%%rdi)\n\tmov %%r9, 328(%%rdi)\n\tmov %%r10, 336(%%rdi)\n\tmov %%r11, 344(%%rdi)\n\tmov %%r12, 352(%%rdi)\n\tmov %%r13, 360(%%rdi)\n\tmov %%r14, 368(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13");
    std::uint64_t s = 0;
    for (int k = 0; k < 47; ++k) s += c[k];
    return s;
}
#define R_xz63 "vpaddq %%zmm6, %%zmm0, %%zmm0\n\tadd %%rdx, %%r8\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%zmm6, %%zmm1, %%zmm1\n\txor %%rax, %%r8\n\timul 248(%%rdi), %%r8\n\tvpaddq %%zmm6, %%zmm2, %%zmm2\n\tshrx %%rbx, %%r8, %%rax\n\txor %%rax, %%r8\n\tvpaddq %%zmm9, %%zmm6, %%zmm6\n\timul 256(%%rdi), %%r8\n\tshrx %%r15, %%r8, %%rax\n\tvpsrlq $30, %%zmm0, %%zmm3\n\txor %%rax, %%r8\n\tadd %%rdx, %%r9\n\tvpsrlq $30, %%zmm1, %%zmm4\n\tshrx %%rsi, %%r9, %%rax\n\txor %%rax, %%r9\n\tvpsrlq $30, %%zmm2, %%zmm5\n\timul 248(%%rdi), %%r9\n\tshrx %%rbx, %%r9, %%rax\n\tvpxorq %%zmm3, %%zmm0, %%zmm0\n\txor %%rax, %%r9\n\timul 256(%%rdi), %%r9\n\tvpxorq %%zmm4, %%zmm1, %%zmm1\n\tshrx %%r15, %%r9, %%rax\n\txor %%rax, %%r9\n\tvpxorq %%zmm5, %%zmm2, %%zmm2\n\tadd %%rdx, %%r10\n\tshrx %%rsi, %%r10, %%rax\n\tvpmullq %%zmm7, %%zmm0, %%zmm0\n\txor %%rax, %%r10\n\timul 248(%%rdi), %%r10\n\tvpmullq %%zmm7, %%zmm1, %%zmm1\n\tshrx %%rbx, %%r10, %%rax\n\txor %%rax, %%r10\n\tvpmullq %%zmm7, %%zmm2, %%zmm2\n\timul 256(%%rdi), %%r10\n\tshrx %%r15, %%r10, %%rax\n\tvpsrlq $27, %%zmm0, %%zmm3\n\txor %%rax, %%r10\n\tadd %%rdx, %%r11\n\tvpsrlq $27, %%zmm1, %%zmm4\n\tshrx %%rsi, %%r11, %%rax\n\txor %%rax, %%r11\n\tvpsrlq $27, %%zmm2, %%zmm5\n\timul 248(%%rdi), %%r11\n\tshrx %%rbx, %%r11, %%rax\n\tvpxorq %%zmm3, %%zmm0, %%zmm0\n\txor %%rax, %%r11\n\timul 256(%%rdi), %%r11\n\tvpxorq %%zmm4, %%zmm1, %%zmm1\n\tshrx %%r15, %%r11, %%rax\n\txor %%rax, %%r11\n\tvpxorq %%zmm5, %%zmm2, %%zmm2\n\tadd %%rdx, %%r12\n\tshrx %%rsi, %%r12, %%rax\n\tvpmullq %%zmm8, %%zmm0, %%zmm0\n\txor %%rax, %%r12\n\timul 248(%%rdi), %%r12\n\tvpmullq %%zmm8, %%zmm1, %%zmm1\n\tshrx %%rbx, %%r12, %%rax\n\txor %%rax, %%r12\n\tvpmullq %%zmm8, %%zmm2, %%zmm2\n\timul 256(%%rdi), %%r12\n\tshrx %%r15, %%r12, %%rax\n\tvpsrlq $31, %%zmm0, %%zmm3\n\txor %%rax, %%r12\n\tadd %%rdx, %%r13\n\tvpsrlq $31, %%zmm1, %%zmm4\n\tshrx %%rsi, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpsrlq $31, %%zmm2, %%zmm5\n\timul 248(%%rdi), %%r13\n\tshrx %%rbx, %%r13, %%rax\n\tvpxorq %%zmm3, %%zmm0, %%zmm0\n\txor %%rax, %%r13\n\timul 256(%%rdi), %%r13\n\tvpxorq %%zmm4, %%zmm1, %%zmm1\n\tshrx %%r15, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpxorq %%zmm5, %%zmm2, %%zmm2\n\tadd $1, %%rdx\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz63(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[24 + 6 + 4];
    for (int j = 0; j < 3; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 6; ++i) c[24 + i] = mix(seed + i);
    c[30] = GOLDEN + 3; c[31] = C1; c[32] = C2; c[33] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tmov 192(%%rdi), %%r8\n\tmov 200(%%rdi), %%r9\n\tmov 208(%%rdi), %%r10\n\tmov 216(%%rdi), %%r11\n\tmov 224(%%rdi), %%r12\n\tmov 232(%%rdi), %%r13\n\tvpbroadcastq 240(%%rdi), %%zmm6\n\tvpbroadcastq 248(%%rdi), %%zmm7\n\tvpbroadcastq 256(%%rdi), %%zmm8\n\tvpbroadcastq 264(%%rdi), %%zmm9\n\tmov 240(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz63 R_xz63 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tmov %%r8, 192(%%rdi)\n\tmov %%r9, 200(%%rdi)\n\tmov %%r10, 208(%%rdi)\n\tmov %%r11, 216(%%rdi)\n\tmov %%r12, 224(%%rdi)\n\tmov %%r13, 232(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "r13", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9");
    std::uint64_t s = 0;
    for (int k = 0; k < 30; ++k) s += c[k];
    return s;
}
#define R_xz73 "vpaddq %%zmm6, %%zmm0, %%zmm0\n\tadd %%rdx, %%r8\n\tshrx %%rsi, %%r8, %%rax\n\txor %%rax, %%r8\n\tvpaddq %%zmm6, %%zmm1, %%zmm1\n\timul 256(%%rdi), %%r8\n\tshrx %%rbx, %%r8, %%rax\n\tvpaddq %%zmm6, %%zmm2, %%zmm2\n\txor %%rax, %%r8\n\timul 264(%%rdi), %%r8\n\tvpaddq %%zmm9, %%zmm6, %%zmm6\n\tshrx %%r15, %%r8, %%rax\n\txor %%rax, %%r8\n\tadd %%rdx, %%r9\n\tvpsrlq $30, %%zmm0, %%zmm3\n\tshrx %%rsi, %%r9, %%rax\n\txor %%rax, %%r9\n\tvpsrlq $30, %%zmm1, %%zmm4\n\timul 256(%%rdi), %%r9\n\tshrx %%rbx, %%r9, %%rax\n\tvpsrlq $30, %%zmm2, %%zmm5\n\txor %%rax, %%r9\n\timul 264(%%rdi), %%r9\n\tvpxorq %%zmm3, %%zmm0, %%zmm0\n\tshrx %%r15, %%r9, %%rax\n\txor %%rax, %%r9\n\tadd %%rdx, %%r10\n\tvpxorq %%zmm4, %%zmm1, %%zmm1\n\tshrx %%rsi, %%r10, %%rax\n\txor %%rax, %%r10\n\tvpxorq %%zmm5, %%zmm2, %%zmm2\n\timul 256(%%rdi), %%r10\n\tshrx %%rbx, %%r10, %%rax\n\tvpmullq %%zmm7, %%zmm0, %%zmm0\n\txor %%rax, %%r10\n\timul 264(%%rdi), %%r10\n\tshrx %%r15, %%r10, %%rax\n\tvpmullq %%zmm7, %%zmm1, %%zmm1\n\txor %%rax, %%r10\n\tadd %%rdx, %%r11\n\tvpmullq %%zmm7, %%zmm2, %%zmm2\n\tshrx %%rsi, %%r11, %%rax\n\txor %%rax, %%r11\n\tvpsrlq $27, %%zmm0, %%zmm3\n\timul 256(%%rdi), %%r11\n\tshrx %%rbx, %%r11, %%rax\n\tvpsrlq $27, %%zmm1, %%zmm4\n\txor %%rax, %%r11\n\timul 264(%%rdi), %%r11\n\tshrx %%r15, %%r11, %%rax\n\tvpsrlq $27, %%zmm2, %%zmm5\n\txor %%rax, %%r11\n\tadd %%rdx, %%r12\n\tvpxorq %%zmm3, %%zmm0, %%zmm0\n\tshrx %%rsi, %%r12, %%rax\n\txor %%rax, %%r12\n\tvpxorq %%zmm4, %%zmm1, %%zmm1\n\timul 256(%%rdi), %%r12\n\tshrx %%rbx, %%r12, %%rax\n\txor %%rax, %%r12\n\tvpxorq %%zmm5, %%zmm2, %%zmm2\n\timul 264(%%rdi), %%r12\n\tshrx %%r15, %%r12, %%rax\n\tvpmullq %%zmm8, %%zmm0, %%zmm0\n\txor %%rax, %%r12\n\tadd %%rdx, %%r13\n\tvpmullq %%zmm8, %%zmm1, %%zmm1\n\tshrx %%rsi, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpmullq %%zmm8, %%zmm2, %%zmm2\n\timul 256(%%rdi), %%r13\n\tshrx %%rbx, %%r13, %%rax\n\txor %%rax, %%r13\n\tvpsrlq $31, %%zmm0, %%zmm3\n\timul 264(%%rdi), %%r13\n\tshrx %%r15, %%r13, %%rax\n\tvpsrlq $31, %%zmm1, %%zmm4\n\txor %%rax, %%r13\n\tadd %%rdx, %%r14\n\tvpsrlq $31, %%zmm2, %%zmm5\n\tshrx %%rsi, %%r14, %%rax\n\txor %%rax, %%r14\n\timul 256(%%rdi), %%r14\n\tvpxorq %%zmm3, %%zmm0, %%zmm0\n\tshrx %%rbx, %%r14, %%rax\n\txor %%rax, %%r14\n\tvpxorq %%zmm4, %%zmm1, %%zmm1\n\timul 264(%%rdi), %%r14\n\tshrx %%r15, %%r14, %%rax\n\tvpxorq %%zmm5, %%zmm2, %%zmm2\n\txor %%rax, %%r14\n\tadd $1, %%rdx\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xz73(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[24 + 7 + 4];
    for (int j = 0; j < 3; ++j) _mm512_storeu_si512(c + 8 * j, _mm512_set_epi64(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j), mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)));
    for (int i = 0; i < 7; ++i) c[24 + i] = mix(seed + i);
    c[31] = GOLDEN + 3; c[32] = C1; c[33] = C2; c[34] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu64 0(%%rdi), %%zmm0\n\tvmovdqu64 64(%%rdi), %%zmm1\n\tvmovdqu64 128(%%rdi), %%zmm2\n\tmov 192(%%rdi), %%r8\n\tmov 200(%%rdi), %%r9\n\tmov 208(%%rdi), %%r10\n\tmov 216(%%rdi), %%r11\n\tmov 224(%%rdi), %%r12\n\tmov 232(%%rdi), %%r13\n\tmov 240(%%rdi), %%r14\n\tvpbroadcastq 248(%%rdi), %%zmm6\n\tvpbroadcastq 256(%%rdi), %%zmm7\n\tvpbroadcastq 264(%%rdi), %%zmm8\n\tvpbroadcastq 272(%%rdi), %%zmm9\n\tmov 248(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xz73 R_xz73 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu64 %%zmm0, 0(%%rdi)\n\tvmovdqu64 %%zmm1, 64(%%rdi)\n\tvmovdqu64 %%zmm2, 128(%%rdi)\n\tmov %%r8, 192(%%rdi)\n\tmov %%r9, 200(%%rdi)\n\tmov %%r10, 208(%%rdi)\n\tmov %%r11, 216(%%rdi)\n\tmov %%r12, 224(%%rdi)\n\tmov %%r13, 232(%%rdi)\n\tmov %%r14, 240(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9");
    std::uint64_t s = 0;
    for (int k = 0; k < 31; ++k) s += c[k];
    return s;
}
#define R_xy38 "vpaddq %%ymm16, %%ymm0, %%ymm0\n\tadd %%rdx, %%r8\n\tvpaddq %%ymm16, %%ymm1, %%ymm1\n\tvpaddq %%ymm16, %%ymm2, %%ymm2\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%ymm16, %%ymm3, %%ymm3\n\tvpaddq %%ymm16, %%ymm4, %%ymm4\n\tvpaddq %%ymm16, %%ymm5, %%ymm5\n\txor %%rax, %%r8\n\tvpaddq %%ymm16, %%ymm6, %%ymm6\n\tvpaddq %%ymm16, %%ymm7, %%ymm7\n\timul 288(%%rdi), %%r8\n\tvpaddq %%ymm19, %%ymm16, %%ymm16\n\tvpsrlq $30, %%ymm0, %%ymm8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tshrx %%rbx, %%r8, %%rax\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tvpsrlq $30, %%ymm3, %%ymm11\n\tvpsrlq $30, %%ymm4, %%ymm12\n\txor %%rax, %%r8\n\tvpsrlq $30, %%ymm5, %%ymm13\n\tvpsrlq $30, %%ymm6, %%ymm14\n\timul 296(%%rdi), %%r8\n\tvpsrlq $30, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tshrx %%r15, %%r8, %%rax\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tadd %%rdx, %%r9\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\tvpmullq %%ymm17, %%ymm0, %%ymm0\n\tvpmullq %%ymm17, %%ymm1, %%ymm1\n\tshrx %%rsi, %%r9, %%rax\n\tvpmullq %%ymm17, %%ymm2, %%ymm2\n\tvpmullq %%ymm17, %%ymm3, %%ymm3\n\txor %%rax, %%r9\n\tvpmullq %%ymm17, %%ymm4, %%ymm4\n\tvpmullq %%ymm17, %%ymm5, %%ymm5\n\tvpmullq %%ymm17, %%ymm6, %%ymm6\n\timul 288(%%rdi), %%r9\n\tvpmullq %%ymm17, %%ymm7, %%ymm7\n\tvpsrlq $27, %%ymm0, %%ymm8\n\tshrx %%rbx, %%r9, %%rax\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\txor %%rax, %%r9\n\tvpsrlq $27, %%ymm4, %%ymm12\n\tvpsrlq $27, %%ymm5, %%ymm13\n\tvpsrlq $27, %%ymm6, %%ymm14\n\timul 296(%%rdi), %%r9\n\tvpsrlq $27, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tshrx %%r15, %%r9, %%rax\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r9\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tadd %%rdx, %%r10\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\tvpmullq %%ymm18, %%ymm0, %%ymm0\n\tshrx %%rsi, %%r10, %%rax\n\tvpmullq %%ymm18, %%ymm1, %%ymm1\n\tvpmullq %%ymm18, %%ymm2, %%ymm2\n\tvpmullq %%ymm18, %%ymm3, %%ymm3\n\txor %%rax, %%r10\n\tvpmullq %%ymm18, %%ymm4, %%ymm4\n\tvpmullq %%ymm18, %%ymm5, %%ymm5\n\timul 288(%%rdi), %%r10\n\tvpmullq %%ymm18, %%ymm6, %%ymm6\n\tvpmullq %%ymm18, %%ymm7, %%ymm7\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tshrx %%rbx, %%r10, %%rax\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tvpsrlq $31, %%ymm2, %%ymm10\n\txor %%rax, %%r10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\tvpsrlq $31, %%ymm4, %%ymm12\n\tvpsrlq $31, %%ymm5, %%ymm13\n\timul 296(%%rdi), %%r10\n\tvpsrlq $31, %%ymm6, %%ymm14\n\tvpsrlq $31, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tshrx %%r15, %%r10, %%rax\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\txor %%rax, %%r10\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tadd $1, %%rdx\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xy38(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 3 + 4];
    for (int j = 0; j < 8; ++j) _mm256_storeu_si256((__m256i *)(c + 4 * j), _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)));
    for (int i = 0; i < 3; ++i) c[32 + i] = mix(seed + i);
    c[35] = GOLDEN + 3; c[36] = C1; c[37] = C2; c[38] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tvpbroadcastq 280(%%rdi), %%ymm16\n\tvpbroadcastq 288(%%rdi), %%ymm17\n\tvpbroadcastq 296(%%rdi), %%ymm18\n\tvpbroadcastq 304(%%rdi), %%ymm19\n\tmov 280(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xy38 R_xy38 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tvmovdqu %%ymm4, 128(%%rdi)\n\tvmovdqu %%ymm5, 160(%%rdi)\n\tvmovdqu %%ymm6, 192(%%rdi)\n\tvmovdqu %%ymm7, 224(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19");
    std::uint64_t s = 0;
    for (int k = 0; k < 35; ++k) s += c[k];
    return s;
}
#define R_xy58 "vpaddq %%ymm16, %%ymm0, %%ymm0\n\tadd %%rdx, %%r8\n\tvpaddq %%ymm16, %%ymm1, %%ymm1\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%ymm16, %%ymm2, %%ymm2\n\tvpaddq %%ymm16, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\tvpaddq %%ymm16, %%ymm4, %%ymm4\n\timul 304(%%rdi), %%r8\n\tvpaddq %%ymm16, %%ymm5, %%ymm5\n\tvpaddq %%ymm16, %%ymm6, %%ymm6\n\tshrx %%rbx, %%r8, %%rax\n\tvpaddq %%ymm16, %%ymm7, %%ymm7\n\txor %%rax, %%r8\n\tvpaddq %%ymm19, %%ymm16, %%ymm16\n\tvpsrlq $30, %%ymm0, %%ymm8\n\timul 312(%%rdi), %%r8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tshrx %%r15, %%r8, %%rax\n\tvpsrlq $30, %%ymm3, %%ymm11\n\txor %%rax, %%r8\n\tvpsrlq $30, %%ymm4, %%ymm12\n\tvpsrlq $30, %%ymm5, %%ymm13\n\tadd %%rdx, %%r9\n\tvpsrlq $30, %%ymm6, %%ymm14\n\tshrx %%rsi, %%r9, %%rax\n\tvpsrlq $30, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\txor %%rax, %%r9\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\timul 304(%%rdi), %%r9\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tshrx %%rbx, %%r9, %%rax\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\txor %%rax, %%r9\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\timul 312(%%rdi), %%r9\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\tvpmullq %%ymm17, %%ymm0, %%ymm0\n\tshrx %%r15, %%r9, %%rax\n\tvpmullq %%ymm17, %%ymm1, %%ymm1\n\txor %%rax, %%r9\n\tvpmullq %%ymm17, %%ymm2, %%ymm2\n\tvpmullq %%ymm17, %%ymm3, %%ymm3\n\tadd %%rdx, %%r10\n\tvpmullq %%ymm17, %%ymm4, %%ymm4\n\tvpmullq %%ymm17, %%ymm5, %%ymm5\n\tshrx %%rsi, %%r10, %%rax\n\tvpmullq %%ymm17, %%ymm6, %%ymm6\n\txor %%rax, %%r10\n\tvpmullq %%ymm17, %%ymm7, %%ymm7\n\tvpsrlq $27, %%ymm0, %%ymm8\n\timul 304(%%rdi), %%r10\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tshrx %%rbx, %%r10, %%rax\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\txor %%rax, %%r10\n\tvpsrlq $27, %%ymm4, %%ymm12\n\tvpsrlq $27, %%ymm5, %%ymm13\n\timul 312(%%rdi), %%r10\n\tvpsrlq $27, %%ymm6, %%ymm14\n\tshrx %%r15, %%r10, %%rax\n\tvpsrlq $27, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\txor %%rax, %%r10\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tadd %%rdx, %%r11\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tshrx %%rsi, %%r11, %%rax\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\txor %%rax, %%r11\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\timul 304(%%rdi), %%r11\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\tvpmullq %%ymm18, %%ymm0, %%ymm0\n\tshrx %%rbx, %%r11, %%rax\n\tvpmullq %%ymm18, %%ymm1, %%ymm1\n\txor %%rax, %%r11\n\tvpmullq %%ymm18, %%ymm2, %%ymm2\n\tvpmullq %%ymm18, %%ymm3, %%ymm3\n\timul 312(%%rdi), %%r11\n\tvpmullq %%ymm18, %%ymm4, %%ymm4\n\tshrx %%r15, %%r11, %%rax\n\tvpmullq %%ymm18, %%ymm5, %%ymm5\n\tvpmullq %%ymm18, %%ymm6, %%ymm6\n\txor %%rax, %%r11\n\tvpmullq %%ymm18, %%ymm7, %%ymm7\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tadd %%rdx, %%r12\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tshrx %%rsi, %%r12, %%rax\n\tvpsrlq $31, %%ymm2, %%ymm10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\txor %%rax, %%r12\n\tvpsrlq $31, %%ymm4, %%ymm12\n\timul 304(%%rdi), %%r12\n\tvpsrlq $31, %%ymm5, %%ymm13\n\tvpsrlq $31, %%ymm6, %%ymm14\n\tshrx %%rbx, %%r12, %%rax\n\tvpsrlq $31, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\txor %%rax, %%r12\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\timul 312(%%rdi), %%r12\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tshrx %%r15, %%r12, %%rax\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\txor %%rax, %%r12\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tadd $1, %%rdx\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xy58(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 5 + 4];
    for (int j = 0; j < 8; ++j) _mm256_storeu_si256((__m256i *)(c + 4 * j), _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)));
    for (int i = 0; i < 5; ++i) c[32 + i] = mix(seed + i);
    c[37] = GOLDEN + 3; c[38] = C1; c[39] = C2; c[40] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tmov 280(%%rdi), %%r11\n\tmov 288(%%rdi), %%r12\n\tvpbroadcastq 296(%%rdi), %%ymm16\n\tvpbroadcastq 304(%%rdi), %%ymm17\n\tvpbroadcastq 312(%%rdi), %%ymm18\n\tvpbroadcastq 320(%%rdi), %%ymm19\n\tmov 296(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xy58 R_xy58 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tvmovdqu %%ymm4, 128(%%rdi)\n\tvmovdqu %%ymm5, 160(%%rdi)\n\tvmovdqu %%ymm6, 192(%%rdi)\n\tvmovdqu %%ymm7, 224(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tmov %%r11, 280(%%rdi)\n\tmov %%r12, 288(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "rax", "rbx", "rdx", "rsi", "r15", "r8", "r9", "r10", "r11", "r12", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19");
    std::uint64_t s = 0;
    for (int k = 0; k < 37; ++k) s += c[k];
    return s;
}
struct Var { const char *nm; std::uint64_t (*fn)(std::uint32_t, std::uint64_t); int lanes; };
static std::atomic<std::uint64_t> sink{0};

static double run_var(const Var &v, int T, std::uint32_t steps, const std::vector<int> &cpus) {
    std::atomic<int> go{0}, ready{0};
    std::vector<std::thread> th;
    for (int i = 0; i < T; ++i)
        th.emplace_back([&, i] {
            cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[i % cpus.size()], &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
            ready.fetch_add(1);
            while (!go.load()) {}
            sink.fetch_add(v.fn(steps, 1234 + i));
        });
    while (ready.load() < T) {}
    auto a = std::chrono::steady_clock::now();
    go.store(1);
    for (auto &t : th) t.join();
    auto b = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(b - a).count();
    return ns / ((double)T * steps * v.lanes);
}

int main() {
    std::vector<int> cpus;
    { cpu_set_t s; sched_getaffinity(0, sizeof s, &s); for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c); }
    const int T = (int)cpus.size();
    std::printf("cpus %d\n", T);
    const Var vars[] = {
        {"al S3V8 u4", k_al<3, 8, 4>, 35},
        {"xy38", xy38, 35},
        {"xz34", xz34, 35},
        {"xz54", xz54, 37},
        {"xz64", xz64, 38},
        {"xz74", xz74, 39},
        {"xz74b", xz74b, 39},
        {"xz75", xz75, 47},
        {"xz63", xz63, 30},
        {"xz73", xz73, 31},
        {"xy58", xy58, 37},
    };
    const std::uint32_t steps = 1u << 23;
    { struct Ck { const char *nm; std::uint64_t (*a)(std::uint32_t, std::uint64_t), (*b)(std::uint32_t, std::uint64_t); };
      const Ck cks[] = {{"xy38", xy38, k_al<3, 8, 4>}, {"xz34", xz34, k_alz<3, 4, 4>}, {"xz54", xz54, k_alz<5, 4, 4>}, {"xz64", xz64, k_alz<6, 4, 4>},
                        {"xz74", xz74, k_alz<7, 4, 4>}, {"xz74b", xz74b, k_alz<7, 4, 4>}, {"xz75", xz75, k_alz<7, 5, 4>}, {"xz63", xz63, k_alz<6, 3, 4>},
                        {"xz73", xz73, k_alz<7, 3, 4>}, {"xy58", xy58, k_al<5, 8, 4>}};
      int bad = 0; for (auto &c : cks) if (c.a(1000, 5) != c.b(1000, 5)) { ++bad; std::printf("ck mismatch %s\n", c.nm); }
      std::printf("ck bad %d\n", bad); }
    for (int rep = 0; rep < 3; ++rep) {
        for (const Var &v : vars) {
            double ns = run_var(v, T, steps, cpus);
            std::printf("%-12s %.5f\n", v.nm, ns);
            std::fflush(stdout);
        }
        std::printf("--\n");
    }
    std::printf("sink %llu\n", (unsigned long long)sink.load());
}
