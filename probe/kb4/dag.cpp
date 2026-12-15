// kb4: multi-rate kernel micro-benchmark (12 pinned threads, same kernel on every thread).
// Per iteration: SF fast scalar lanes advance RS rounds, VF fast ymm vectors advance RV rounds, SS scalar lanes and
// VS ymm vectors advance 1 round. Fast-lane rounds are interleaved with the slow work so the OoO core can overlap
// the long dependent chain with independent vector work. Prints per-thread iteration time (ns), fast-lane ns/round
// and chip-wide ns per lane-round. Question: does a port-bound kernel keep its throughput while a few lanes get
// 2-3 rounds per iteration (latency ~2.6 ns/round)?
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

template <int SF, int RS, int SS, int VF, int RV, int VS>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static std::uint64_t k_mr(std::uint32_t iters, std::uint64_t seed) {
    constexpr int RM = (RS > RV ? RS : RV) > 1 ? (RS > RV ? RS : RV) : 1;
    std::uint64_t xf[SF > 0 ? SF : 1], bf[SF > 0 ? SF : 1], xs[SS > 0 ? SS : 1], bs[SS > 0 ? SS : 1];
    __m256i vfx[VF > 0 ? VF : 1], vfb[VF > 0 ? VF : 1], vsx[VS > 0 ? VS : 1], vsb[VS > 0 ? VS : 1];
    for (int i = 0; i < SF; ++i) { xf[i] = mix(seed + i); bf[i] = GOLDEN + i * 7; }
    for (int i = 0; i < SS; ++i) { xs[i] = mix(seed + 50 + i); bs[i] = GOLDEN + i * 5; }
    for (int j = 0; j < VF; ++j) { vfx[j] = _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)); vfb[j] = _mm256_set_epi64x(GOLDEN + 1 + j, GOLDEN + 5, GOLDEN + 9 * j, GOLDEN); }
    for (int j = 0; j < VS; ++j) { vsx[j] = _mm256_set_epi64x(mix(seed + 500 + j), mix(seed + 600 + j), mix(seed + 700 + j), mix(seed + 800 + j)); vsb[j] = _mm256_set_epi64x(GOLDEN + 3 + j, GOLDEN + 7, GOLDEN + 11 * j, GOLDEN + 2); }
    const __m256i one = _mm256_set1_epi64x(1), rv = _mm256_set1_epi64x(RV);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
    for (std::uint32_t it = 0; it < iters; ++it) {
#pragma GCC unroll 4
        for (int q = 0; q < RM; ++q) {
            if (q < RV) {
#pragma GCC unroll 4
                for (int j = 0; j < VF; ++j) {
                    __m256i b = q == 0 ? vfb[j] : _mm256_add_epi64(vfb[j], _mm256_set1_epi64x(q));
                    vfx[j] = vmixq(_mm256_add_epi64(vfx[j], b));
                }
            }
            if (q < RS) {
#pragma GCC unroll 4
                for (int i = 0; i < SF; ++i) xf[i] = mix_shrx(xf[i] + (bf[i] + q), c30, c27, c31, m1, m2);
            }
            // slow work chunk q of RM
#pragma GCC unroll 8
            for (int j = q * VS / RM; j < (q + 1) * VS / RM; ++j) { vsx[j] = vmixq(_mm256_add_epi64(vsx[j], vsb[j])); vsb[j] = _mm256_add_epi64(vsb[j], one); }
#pragma GCC unroll 4
            for (int i = q * SS / RM; i < (q + 1) * SS / RM; ++i) { xs[i] = mix_shrx(xs[i] + bs[i], c30, c27, c31, m1, m2); bs[i] += 1; }
        }
#pragma GCC unroll 4
        for (int j = 0; j < VF; ++j) vfb[j] = _mm256_add_epi64(vfb[j], rv);
#pragma GCC unroll 4
        for (int i = 0; i < SF; ++i) bf[i] += RS;
    }
    std::uint64_t s = 0;
    alignas(32) std::uint64_t t[4];
    for (int i = 0; i < SF; ++i) s += xf[i];
    for (int i = 0; i < SS; ++i) s += xs[i];
    for (int j = 0; j < VF; ++j) { _mm256_store_si256((__m256i *)t, vfx[j]); s += t[0] + t[1] + t[2] + t[3]; }
    for (int j = 0; j < VS; ++j) { _mm256_store_si256((__m256i *)t, vsx[j]); s += t[0] + t[1] + t[2] + t[3]; }
    return s;
}
struct Var { const char *nm; std::uint64_t (*fn)(std::uint32_t, std::uint64_t); int sf, rs, ss, vf, rv, vs; };
#define V(nm, a, b, c, d, e, f) {nm, k_mr<a, b, c, d, e, f>, a, b, c, d, e, f}
static std::atomic<std::uint64_t> sink{0};

static double run_var(const Var &v, int T, std::uint32_t iters, const std::vector<int> &cpus) {
    std::atomic<int> go{0}, ready{0};
    std::vector<std::thread> th;
    for (int i = 0; i < T; ++i)
        th.emplace_back([&, i] {
            cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[i % cpus.size()], &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
            ready.fetch_add(1);
            while (!go.load()) {}
            sink.fetch_add(v.fn(iters, 1234 + i));
        });
    while (ready.load() < T) {}
    auto a = std::chrono::steady_clock::now();
    go.store(1);
    for (auto &t : th) t.join();
    auto b = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(b - a).count() / iters; // ns per iteration (per thread)
}

int main() {
    std::vector<int> cpus;
    { cpu_set_t s; sched_getaffinity(0, sizeof s, &s); for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c); }
    const int T = (int)cpus.size();
    std::printf("cpus %d\n", T);
    const Var vars[] = {
        V("S2V4", 0, 1, 2, 0, 1, 4),
        V("S3V6", 0, 1, 3, 0, 1, 6),
        V("S3V8", 0, 1, 3, 0, 1, 8),
        V("V8", 0, 1, 0, 0, 1, 8),
        V("V6", 0, 1, 0, 0, 1, 6),
        V("F1r2 S2V8", 1, 2, 2, 0, 1, 8),
        V("F2r2 S1V8", 2, 2, 1, 0, 1, 8),
        V("F2r3 S1V8", 2, 3, 1, 0, 1, 8),
        V("F3r3 V8", 3, 3, 0, 0, 1, 8),
        V("F2r3 V8", 2, 3, 0, 0, 1, 8),
        V("F1r3 V8", 1, 3, 0, 0, 1, 8),
        V("F2r3 V6", 2, 3, 0, 0, 1, 6),
        V("F3r2 V6", 3, 2, 0, 0, 1, 6),
        V("F2r2 V4", 2, 2, 0, 0, 1, 4),
        V("F2r2 S1V4", 2, 2, 1, 0, 1, 4),
        V("Y1r2 S3V7", 0, 1, 3, 1, 2, 7),
        V("Y2r2 S3V6", 0, 1, 3, 2, 2, 6),
        V("Y1r3 S3V7", 0, 1, 3, 1, 3, 7),
        V("Y2r3 S3V6", 0, 1, 3, 2, 3, 6),
        V("Y1r2 S2V3", 0, 1, 2, 1, 2, 3),
        V("Y2r3 F2r3 V6", 2, 3, 0, 2, 3, 6),
        V("Y1r3 F2r3 S1V7", 2, 3, 1, 1, 3, 7),
    };
    const std::uint32_t iters = 1u << 21;
    std::printf("%-16s %8s %8s %9s\n", "var", "it_ns", "fast_ns", "agg_ns");
    for (int rep = 0; rep < 3; ++rep) {
        for (const Var &v : vars) {
            double it = run_var(v, T, iters, cpus);
            int lr = v.sf * v.rs + v.ss + 4 * v.vf * v.rv + 4 * v.vs;
            double fast = v.sf ? it / v.rs : v.vf ? it / v.rv : it;
            std::printf("%-16s %8.3f %8.3f %9.5f\n", v.nm, it, fast, it / ((double)T * lr));
            std::fflush(stdout);
        }
        std::printf("--\n");
    }
    std::printf("sink %llu\n", (unsigned long long)sink.load());
}
