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
#include "xk5.inc"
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
