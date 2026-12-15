// skew microbenchmark: k ymm chains in one thread, program order in-phase vs skewed
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <sched.h>
#include <pthread.h>
typedef std::uint64_t u64;
static const u64 G = 0x9E3779B97F4A7C15ULL, M1 = 0xBF58476D1CE4E5B9ULL, M2 = 0x94D049BB133111EBULL;
#define T __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline))
#define TI __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), always_inline)) inline
// segments of one round: A: s=x+b; a=s^(s>>30); t=a*M1   B: u=t^(t>>27); w=u*M2   C: y=w^(w>>31)
struct Y { __m256i x, b; };
TI __m256i segA(__m256i x, __m256i b) { __m256i s = _mm256_add_epi64(x, b); s = _mm256_xor_si256(s, _mm256_srli_epi64(s, 30)); return _mm256_mullo_epi64(s, _mm256_set1_epi64x(M1)); }
TI __m256i segB(__m256i t) { t = _mm256_xor_si256(t, _mm256_srli_epi64(t, 27)); return _mm256_mullo_epi64(t, _mm256_set1_epi64x(M2)); }
TI __m256i segC(__m256i w) { return _mm256_xor_si256(w, _mm256_srli_epi64(w, 31)); }
TI __m256i full(__m256i x, __m256i b) { return segC(segB(segA(x, b))); }
// in-phase: V chains, per round all chains full round, b+=1 each
template <int V> T u64 inphase(u64 steps, u64 seed) {
  __m256i x[V], b[V]; const __m256i one = _mm256_set1_epi64x(1);
  for (int j = 0; j < V; ++j) { x[j] = _mm256_set_epi64x(seed+4*j, seed+4*j+1, seed+4*j+2, seed+4*j+3); b[j] = _mm256_set_epi64x(G+j, G+2*j, G+3*j, G+4*j); }
  for (u64 r = 0; r < steps; ++r) {
#pragma GCC unroll 8
    for (int j = 0; j < V; ++j) { x[j] = full(x[j], b[j]); b[j] = _mm256_add_epi64(b[j], one); }
  }
  u64 s = 0; alignas(32) u64 t[4];
  for (int j = 0; j < V; ++j) { _mm256_store_si256((__m256i*)t, x[j]); s += t[0]^t[1]^t[2]^t[3]; }
  return s;
}
// skewed 3-stage software pipeline: chain j is at stage (j mod 3). Each iteration: every chain advances one segment.
// state per chain: v = current value, st = which segment next. We unroll 3 iterations so that st is static.
// iteration pattern (3 sub-steps make 1 round for each chain):
template <int V> T u64 skew3(u64 steps, u64 seed) {
  __m256i x[V], b[V]; const __m256i one = _mm256_set1_epi64x(1);
  for (int j = 0; j < V; ++j) { x[j] = _mm256_set_epi64x(seed+4*j, seed+4*j+1, seed+4*j+2, seed+4*j+3); b[j] = _mm256_set_epi64x(G+j, G+2*j, G+3*j, G+4*j); }
  // prologue: chain j does (j%3) segments ahead
  __m256i v[V];
  for (int j = 0; j < V; ++j) {
    v[j] = x[j];
    if (j % 3 >= 1) { v[j] = segA(v[j], b[j]); }
    if (j % 3 >= 2) { v[j] = segB(v[j]); }
  }
  // now chain j is at phase p=j%3: p=0 needs A next, p=1 needs B next, p=2 needs C next
  for (u64 r = 0; r < steps; ++r) {
    // sub-step 0
#pragma GCC unroll 8
    for (int j = 0; j < V; ++j) {
      int p = j % 3;
      if (p == 0) v[j] = segA(v[j], b[j]);
      else if (p == 1) v[j] = segB(v[j]);
      else { v[j] = segC(v[j]); b[j] = _mm256_add_epi64(b[j], one); }
    }
#pragma GCC unroll 8
    for (int j = 0; j < V; ++j) {
      int p = j % 3;
      if (p == 0) v[j] = segB(v[j]);
      else if (p == 1) { v[j] = segC(v[j]); b[j] = _mm256_add_epi64(b[j], one); }
      else v[j] = segA(v[j], b[j]);
    }
#pragma GCC unroll 8
    for (int j = 0; j < V; ++j) {
      int p = j % 3;
      if (p == 0) { v[j] = segC(v[j]); b[j] = _mm256_add_epi64(b[j], one); }
      else if (p == 1) v[j] = segA(v[j], b[j]);
      else v[j] = segB(v[j]);
    }
  }
  u64 s = 0; alignas(32) u64 t[4];
  for (int j = 0; j < V; ++j) { _mm256_store_si256((__m256i*)t, v[j]); s += t[0]^t[1]^t[2]^t[3]; }
  return s;
}
// 2-way skew: chain pairs half round apart (segments AB | C+? ) use split after first mul: H1 = A, H2 = B,C
template <int V> T u64 skew2(u64 steps, u64 seed) {
  __m256i b[V], v[V]; const __m256i one = _mm256_set1_epi64x(1);
  for (int j = 0; j < V; ++j) { v[j] = _mm256_set_epi64x(seed+4*j, seed+4*j+1, seed+4*j+2, seed+4*j+3); b[j] = _mm256_set_epi64x(G+j, G+2*j, G+3*j, G+4*j); }
  for (int j = 0; j < V; ++j) if (j & 1) v[j] = segA(v[j], b[j]);
  for (u64 r = 0; r < steps; ++r) {
#pragma GCC unroll 8
    for (int j = 0; j < V; ++j) {
      if (!(j & 1)) v[j] = segA(v[j], b[j]);
      else { v[j] = segC(segB(v[j])); b[j] = _mm256_add_epi64(b[j], one); }
    }
#pragma GCC unroll 8
    for (int j = 0; j < V; ++j) {
      if (!(j & 1)) { v[j] = segC(segB(v[j])); b[j] = _mm256_add_epi64(b[j], one); }
      else v[j] = segA(v[j], b[j]);
    }
  }
  u64 s = 0; alignas(32) u64 t[4];
  for (int j = 0; j < V; ++j) { _mm256_store_si256((__m256i*)t, v[j]); s += t[0]^t[1]^t[2]^t[3]; }
  return s;
}
typedef u64 (*F)(u64, u64);
struct Var { const char *name; F f; int lanes; };
static Var vars[] = {
  {"Y1", inphase<1>, 4}, {"Y2", inphase<2>, 8}, {"Y3", inphase<3>, 12}, {"Y4", inphase<4>, 16},
  {"Y2s2", skew2<2>, 8}, {"Y4s2", skew2<4>, 16}, {"Y3s3", skew3<3>, 12}, {"Y2s3", skew3<2>, 8}, {"Y6s3", skew3<6>, 24},
};
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
int main(int argc, char **argv) {
  int nth = argc > 1 ? atoi(argv[1]) : 1; u64 steps = argc > 2 ? atoll(argv[2]) : 50000000ULL;
  int stride = argc > 3 ? atoi(argv[3]) : 2;
  for (int rep = 0; rep < 2; ++rep)
  for (auto &vv : vars) {
    std::vector<double> ns(nth); std::vector<std::thread> th; volatile u64 sink = 0;
    for (int t = 0; t < nth; ++t) th.emplace_back([&, t] { pin(t * stride); auto a = std::chrono::steady_clock::now(); u64 s = vv.f(steps, t + 1); auto b = std::chrono::steady_clock::now(); sink += s; ns[t] = std::chrono::duration<double, std::nano>(b - a).count() / steps; });
    for (auto &t : th) t.join();
    double mx = 0, sum = 0; for (double d : ns) { mx = std::max(mx, d); sum += d; }
    printf("%-6s lanes %2d  ns/round avg %.3f max %.3f\n", vv.name, vv.lanes, sum / nth, mx);
  }
}
