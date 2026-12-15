// sk7: LW scalar chain next to vector-only siblings, FW next to Y4, k=10/15 shapes at T12, aligned S3V8 op order.
// sk6: T12 throughput kernels (production run_mixedq<S,V> vs explicit-register lockstep asm x<S><V>) and FW pairs
// (fast-worker kernel on even CPUs | throughput kernel on the SMT siblings).
// sk5: T12 (both SMT siblings run the same kernel) and T6: production run_mixedq<S, V> vs lockstep asm lsy_S_V.
// (old sk3 header follows)
// sk3: TRUE runtime phase offsets between independent mix chains in one thread (judge = Zen 4).
// sk2 only skewed program order, which does not move the dataflow timing (all chains start at t=0 and stay in
// phase). Here chain c either starts c*D cycles late (D dependent vpaddq of an opaque zero: "free" offset), or its
// first xor of every round is a vpternlogq (a ^ b, imm 0x3c) that also *reads* a value of chain c-1 that becomes
// ready D+2 cycles into chain c-1's round ("coupled": chain c can never run less than D cycles behind chain c-1).
// Same values as the plain kernel (checksums printed). Output ns/round per chain, T6 = one thread per core.
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <algorithm>
#pragma GCC target("avx512f,avx512dq,avx512vl,bmi2")
typedef std::uint64_t u64;
static constexpr u64 GOLDEN = 0x9E3779B97F4A7C15ULL, C1 = 0xBF58476D1CE4E5B9ULL, C2 = 0x94D049BB133111EBULL;
static inline u64 mix(u64 x) { x = (x ^ (x >> 30)) * C1; x = (x ^ (x >> 27)) * C2; return x ^ (x >> 31); }
#define TGT __attribute__((target("avx512f,avx512dq,avx512vl,bmi2")))
#define AI __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), always_inline)) inline

struct VY { typedef __m256i T; static AI T set1(u64 a) { return _mm256_set1_epi64x(a); }
  static AI T add(T a, T b) { return _mm256_add_epi64(a, b); } static AI T xr(T a, T b) { return _mm256_xor_si256(a, b); }
  static AI T xr3(T a, T b, T c) { asm("vpternlogq $0x3c, %2, %1, %0" : "+v"(a) : "v"(b), "v"(c)); return a; }
  static AI T padd(T a, T z) { asm("vpaddq %1, %0, %0" : "+v"(a) : "v"(z)); return a; }
  static AI T mul(T a, T b) { return _mm256_mullo_epi64(a, b); }
  template <int K> static AI T shr(T a) { return _mm256_srli_epi64(a, K); }
  static AI T init(u64 s) { return _mm256_set_epi64x(mix(s), mix(s + 1), mix(s + 2), mix(s + 3)); }
  static AI u64 fold(T a) { alignas(32) u64 t[4]; _mm256_store_si256((T *)t, a); return t[0] ^ t[1] ^ t[2] ^ t[3]; }
  static constexpr int W = 4; };
struct VZ { typedef __m512i T; static AI T set1(u64 a) { return _mm512_set1_epi64(a); }
  static AI T add(T a, T b) { return _mm512_add_epi64(a, b); } static AI T xr(T a, T b) { return _mm512_xor_si512(a, b); }
  static AI T xr3(T a, T b, T c) { asm("vpternlogq $0x3c, %2, %1, %0" : "+v"(a) : "v"(b), "v"(c)); return a; }
  static AI T padd(T a, T z) { asm("vpaddq %1, %0, %0" : "+v"(a) : "v"(z)); return a; }
  static AI T mul(T a, T b) { return _mm512_mullo_epi64(a, b); }
  template <int K> static AI T shr(T a) { return _mm512_srli_epi64(a, K); }
  static AI T init(u64 s) { return _mm512_set_epi64(mix(s), mix(s + 1), mix(s + 2), mix(s + 3), mix(s + 4), mix(s + 5), mix(s + 6), mix(s + 7)); }
  static AI u64 fold(T a) { alignas(64) u64 t[8]; _mm512_store_si512(t, a); u64 r = 0; for (int i = 0; i < 8; ++i) r ^= t[i]; return r; }
  static constexpr int W = 8; };

static inline u64 mix_shrx(u64 x, u64 c30, u64 c27, u64 c31, u64 m1, u64 m2) {
  u64 t;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c30)); x = (x ^ t) * m1;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c27)); x = (x ^ t) * m2;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c31)); return x ^ t;
}
template <int N, int D = 0> TGT __attribute__((noinline)) u64 kern_s(u64 iters, u64 seed) {
  u64 x[N], b[N];
  for (int i = 0; i < N; ++i) { x[i] = mix(seed * 64 + i); b[i] = GOLDEN + 5 * i; }
  u64 c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2, zr = 0;
  asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2), "+r"(zr));
  if constexpr (D > 0)
    for (int i = 1; i < N; ++i)
      for (int k = 0; k < i * D; ++k) asm("add %1, %0" : "+r"(x[i]) : "r"(zr));
  for (u64 it = 0; it < iters; ++it) {
#pragma GCC unroll 4
    for (int i = 0; i < N; ++i) x[i] = mix_shrx(x[i] + b[i], c30, c27, c31, m1, m2);
#pragma GCC unroll 4
    for (int i = 0; i < N; ++i) x[i] = mix_shrx(x[i] + (b[i] + 1), c30, c27, c31, m1, m2);
#pragma GCC unroll 4
    for (int i = 0; i < N; ++i) b[i] += 2;
  }
  u64 r = 0;
  for (int i = 0; i < N; ++i) r += x[i];
  return r;
}
typedef u64 (*KF)(u64, u64);
static std::atomic<u64> sink{0};
struct Res { double a_avg, a_max, b_avg, b_max; u64 ck; };
static Res run(KF fa, KF fb, const std::vector<int> &ca, const std::vector<int> &cb, u64 iters, u64 iters_b) {
  const int na = (int)ca.size(), nb = fb ? (int)cb.size() : 0, n = na + nb;
  std::vector<double> ns(n);
  std::vector<u64> ck(n);
  std::atomic<int> ready{0}, go{0}, doneA{0};
  std::vector<std::thread> th;
  for (int i = 0; i < n; ++i)
    th.emplace_back([&, i] {
      cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(i < na ? ca[i] : cb[i - na], &cs);
      pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
      ready.fetch_add(1);
      while (!go.load(std::memory_order_acquire)) {}
      auto a = std::chrono::steady_clock::now();
      u64 r = i < na ? fa(iters, 77) : fb(iters_b, 99 + i);
      auto b = std::chrono::steady_clock::now();
      ns[i] = std::chrono::duration<double, std::nano>(b - a).count() / (2.0 * (i < na ? iters : iters_b));
      ck[i] = r;
      if (i < na) doneA.fetch_add(1);
      else while (doneA.load() < na) r += fb(iters / 16 + 1, r);
      sink.fetch_add(r);
    });
  while (ready.load() < n) {}
  go.store(1, std::memory_order_release);
  for (auto &t : th) t.join();
  Res R{0, 0, 0, 0, ck[0]};
  for (int i = 0; i < na; ++i) { R.a_avg += ns[i] / na; R.a_max = std::max(R.a_max, ns[i]); }
  for (int i = na; i < n; ++i) { R.b_avg += ns[i] / nb; R.b_max = std::max(R.b_max, ns[i]); }
  return R;
}
template <class V> struct Ch { typename V::T x, t, b, b1; };
// op I (0..17) of a 2-round block; b handling as in run_z1u2 (b+1 formed off the chain, b += 2 per block)
template <class V, int I> AI void op(Ch<V> &c, typename V::T m1, typename V::T m2, typename V::T one, typename V::T two) {
  constexpr int J = I % 9;
  if constexpr (J == 0) { if constexpr (I == 0) { c.x = V::add(c.x, c.b); c.b1 = V::add(c.b, one); } else { c.x = V::add(c.x, c.b1); c.b = V::add(c.b, two); } }
  else if constexpr (J == 1) c.t = V::template shr<30>(c.x);
  else if constexpr (J == 2) c.x = V::xr(c.x, c.t);
  else if constexpr (J == 3) c.x = V::mul(c.x, m1);
  else if constexpr (J == 4) c.t = V::template shr<27>(c.x);
  else if constexpr (J == 5) c.x = V::xr(c.x, c.t);
  else if constexpr (J == 6) c.x = V::mul(c.x, m2);
  else if constexpr (J == 7) c.t = V::template shr<31>(c.x);
  else c.x = V::xr(c.x, c.t);
}
// compile-time unrolled slots: slot S, chain c executes op (S + D_c) % 18
template <class V, int S, int c, int... D> AI void slot_c(Ch<V> *ch, typename V::T m1, typename V::T m2, typename V::T one, typename V::T two) {
  constexpr int d[] = {D...};
  if constexpr (c < (int)sizeof...(D)) { op<V, (S + d[c]) % 18>(ch[c], m1, m2, one, two); slot_c<V, S, c + 1, D...>(ch, m1, m2, one, two); }
}
template <class V, int S, int... D> AI void slots(Ch<V> *ch, typename V::T m1, typename V::T m2, typename V::T one, typename V::T two) {
  if constexpr (S < 18) { slot_c<V, S, 0, D...>(ch, m1, m2, one, two); slots<V, S + 1, D...>(ch, m1, m2, one, two); }
}
// prologue: chain c runs ops 0..L-1
template <class V, int I, int L> AI void pro(Ch<V> &c, typename V::T m1, typename V::T m2, typename V::T one, typename V::T two) {
  if constexpr (I < L) { op<V, I>(c, m1, m2, one, two); pro<V, I + 1, L>(c, m1, m2, one, two); }
}
template <class V, int c, int... D> AI void pros(Ch<V> *ch, typename V::T m1, typename V::T m2, typename V::T one, typename V::T two) {
  constexpr int d[] = {D...};
  if constexpr (c < (int)sizeof...(D)) { pro<V, 0, d[c]>(ch[c], m1, m2, one, two); pros<V, c + 1, D...>(ch, m1, m2, one, two); }
}
template <class V, int... D> TGT __attribute__((noinline)) u64 kern(u64 iters, u64 seed) {
  constexpr int C = sizeof...(D);
  Ch<V> ch[C];
#pragma GCC unroll 8
  for (int c = 0; c < C; ++c) { ch[c].x = V::init(seed * 64 + 8 * c); ch[c].b = V::set1(GOLDEN + 3 * c); ch[c].t = ch[c].x; ch[c].b1 = ch[c].b; }
  typename V::T m1 = V::set1(C1), m2 = V::set1(C2), one = V::set1(1), two = V::set1(2);
  pros<V, 0, D...>(ch, m1, m2, one, two);
  for (u64 it = 0; it < iters; ++it) slots<V, 0, D...>(ch, m1, m2, one, two);
  u64 r = 0;
#pragma GCC unroll 8
  for (int c = 0; c < C; ++c) r += V::fold(ch[c].x);
  return r;
}
// exact copy of dag.cpp run_z1u2 loop (calibration against up72: 2.60-2.61)
TGT __attribute__((noinline)) u64 kern_z1u2(u64 iters, u64 seed) {
  __m512i vx = VZ::init(seed * 64), vb = _mm512_set1_epi64(GOLDEN);
  const __m512i one = _mm512_set1_epi64(1), two = _mm512_set1_epi64(2);
  auto vmix8 = [](__m512i x) __attribute__((always_inline)) {
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 30)); x = _mm512_mullo_epi64(x, _mm512_set1_epi64(C1));
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27)); x = _mm512_mullo_epi64(x, _mm512_set1_epi64(C2));
    return _mm512_xor_si512(x, _mm512_srli_epi64(x, 31)); };
  for (u64 it = 0; it < iters; ++it) {
    vx = vmix8(_mm512_add_epi64(vx, vb));
    vx = vmix8(_mm512_add_epi64(vx, _mm512_add_epi64(vb, one)));
    vb = _mm512_add_epi64(vb, two);
  }
  return VZ::fold(vx);
}
// copy of dag.cpp v65 run_mixedq<0, V> (K == 1 path): 4 rounds per iteration, compiler-scheduled
TGT static inline __m256i vmixq(__m256i x) {
  x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 30)); x = _mm256_mullo_epi64(x, _mm256_set1_epi64x(C1));
  x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 27)); x = _mm256_mullo_epi64(x, _mm256_set1_epi64x(C2));
  return _mm256_xor_si256(x, _mm256_srli_epi64(x, 31));
}
// copy of dag.cpp run_mixedq<S, V> (K == 1 path, 4 rounds per iteration, compiler-scheduled)
template <int S, int V> TGT __attribute__((noinline)) u64 prodq(u64 iters, u64 seed) {
  __m256i vx[V > 0 ? V : 1], vb[V > 0 ? V : 1];
  u64 x[S > 0 ? S : 1], b[S > 0 ? S : 1];
  for (int j = 0; j < V; ++j) { vx[j] = VY::init(seed * 64 + 8 * j); vb[j] = VY::set1(GOLDEN + 3 * j); }
  for (int i = 0; i < S; ++i) { x[i] = mix(seed * 64 + 100 + i); b[i] = GOLDEN + 5 * i; }
  const __m256i one = _mm256_set1_epi64x(1);
  u64 c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
  asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
  for (u64 r = 0; r < iters / 2; ++r) {
#pragma GCC unroll 4
    for (int u = 0; u < 4; ++u) {
#pragma GCC unroll 8
      for (int j = 0; j < V; ++j) { vx[j] = vmixq(_mm256_add_epi64(vx[j], vb[j])); vb[j] = _mm256_add_epi64(vb[j], one); }
#pragma GCC unroll 4
      for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + (b[i] + u), c30, c27, c31, m1, m2);
    }
#pragma GCC unroll 4
    for (int i = 0; i < S; ++i) b[i] += 4;
  }
  u64 r = 0;
  for (int j = 0; j < V; ++j) r += VY::fold(vx[j]) * (2 * j + 1);
  for (int i = 0; i < S; ++i) r += x[i] * (7 + 2 * i);
  return r;
}
TGT __attribute__((noinline)) u64 spin(u64 iters, u64) { for (u64 i = 0; i < iters / 4; ++i) _mm_pause(); return 0; }
TGT __attribute__((noinline)) u64 lsy_0_1(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), b0 = VY::set1(GOLDEN + 3 * 0), t0;
  u64 sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1;
}
TGT __attribute__((noinline)) u64 lsy_1_1(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), b0 = VY::set1(GOLDEN + 3 * 0), t0;
  u64 sx0 = mix(seed * 64 + 100 + 0), sb0 = GOLDEN + 5 * 0, st0, sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + sx0 * 7;
}
TGT __attribute__((noinline)) u64 lsy_2_1(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), b0 = VY::set1(GOLDEN + 3 * 0), t0;
  u64 sx0 = mix(seed * 64 + 100 + 0), sx1 = mix(seed * 64 + 100 + 1), sb0 = GOLDEN + 5 * 0, sb1 = GOLDEN + 5 * 1, st0, st1, sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "add %[sb1], %[sx1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "add $1, %[sb0]\n\t"
      "add $1, %[sb1]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $30, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "imul %[sm1], %[sx1]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $27, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "imul %[sm2], %[sx1]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $31, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "add %[sb1], %[sx1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "add $1, %[sb0]\n\t"
      "add $1, %[sb1]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $30, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "imul %[sm1], %[sx1]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $27, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "imul %[sm2], %[sx1]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $31, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      : [x0] "+v"(x0), [b0] "+v"(b0), [t0] "=&v"(t0), [sx0] "+r"(sx0), [sx1] "+r"(sx1), [sb0] "+r"(sb0), [sb1] "+r"(sb1), [st0] "=&r"(st0), [st1] "=&r"(st1)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + sx0 * 7 + sx1 * 9;
}
TGT __attribute__((noinline)) u64 lsy_0_2(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), t0, t1;
  u64 sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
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
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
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
      : [x0] "+v"(x0), [x1] "+v"(x1), [b0] "+v"(b0), [b1] "+v"(b1), [t0] "=&v"(t0), [t1] "=&v"(t1)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3;
}
TGT __attribute__((noinline)) u64 lsy_1_2(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), t0, t1;
  u64 sx0 = mix(seed * 64 + 100 + 0), sb0 = GOLDEN + 5 * 0, st0, sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [b0] "+v"(b0), [b1] "+v"(b1), [t0] "=&v"(t0), [t1] "=&v"(t1), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + sx0 * 7;
}
TGT __attribute__((noinline)) u64 lsy_2_2(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), t0, t1;
  u64 sx0 = mix(seed * 64 + 100 + 0), sx1 = mix(seed * 64 + 100 + 1), sb0 = GOLDEN + 5 * 0, sb1 = GOLDEN + 5 * 1, st0, st1, sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "add %[sb1], %[sx1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "add $1, %[sb0]\n\t"
      "add $1, %[sb1]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $30, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "imul %[sm1], %[sx1]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $27, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "imul %[sm2], %[sx1]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $31, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "add %[sb1], %[sx1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "add $1, %[sb0]\n\t"
      "add $1, %[sb1]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $30, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "imul %[sm1], %[sx1]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $27, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "imul %[sm2], %[sx1]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $31, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [b0] "+v"(b0), [b1] "+v"(b1), [t0] "=&v"(t0), [t1] "=&v"(t1), [sx0] "+r"(sx0), [sx1] "+r"(sx1), [sb0] "+r"(sb0), [sb1] "+r"(sb1), [st0] "=&r"(st0), [st1] "=&r"(st1)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + sx0 * 7 + sx1 * 9;
}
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
// ---- aligned kernel: all chains at the same round; one shared counter (vector + scalar) ----
template <int S, int V, int U>
__attribute__((target("avx512f,avx512dq,avx512vl"))) __attribute__((noinline)) std::uint64_t k_al(std::uint32_t steps, std::uint64_t seed) {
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

#define R_xy38 "vpaddq %%ymm16, %%ymm0, %%ymm0\n\tadd %%rdx, %%r8\n\tvpaddq %%ymm16, %%ymm1, %%ymm1\n\tvpaddq %%ymm16, %%ymm2, %%ymm2\n\tshrx %%rsi, %%r8, %%rax\n\tvpaddq %%ymm16, %%ymm3, %%ymm3\n\tvpaddq %%ymm16, %%ymm4, %%ymm4\n\tvpaddq %%ymm16, %%ymm5, %%ymm5\n\txor %%rax, %%r8\n\tvpaddq %%ymm16, %%ymm6, %%ymm6\n\tvpaddq %%ymm16, %%ymm7, %%ymm7\n\timul 288(%%rdi), %%r8\n\tvpaddq %%ymm19, %%ymm16, %%ymm16\n\tvpsrlq $30, %%ymm0, %%ymm8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tshrx %%rbx, %%r8, %%rax\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tvpsrlq $30, %%ymm3, %%ymm11\n\tvpsrlq $30, %%ymm4, %%ymm12\n\txor %%rax, %%r8\n\tvpsrlq $30, %%ymm5, %%ymm13\n\tvpsrlq $30, %%ymm6, %%ymm14\n\timul 296(%%rdi), %%r8\n\tvpsrlq $30, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tshrx %%r15, %%r8, %%rax\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r8\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tadd %%rdx, %%r9\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\tvpmullq %%ymm17, %%ymm0, %%ymm0\n\tvpmullq %%ymm17, %%ymm1, %%ymm1\n\tshrx %%rsi, %%r9, %%rax\n\tvpmullq %%ymm17, %%ymm2, %%ymm2\n\tvpmullq %%ymm17, %%ymm3, %%ymm3\n\txor %%rax, %%r9\n\tvpmullq %%ymm17, %%ymm4, %%ymm4\n\tvpmullq %%ymm17, %%ymm5, %%ymm5\n\tvpmullq %%ymm17, %%ymm6, %%ymm6\n\timul 288(%%rdi), %%r9\n\tvpmullq %%ymm17, %%ymm7, %%ymm7\n\tvpsrlq $27, %%ymm0, %%ymm8\n\tshrx %%rbx, %%r9, %%rax\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\txor %%rax, %%r9\n\tvpsrlq $27, %%ymm4, %%ymm12\n\tvpsrlq $27, %%ymm5, %%ymm13\n\tvpsrlq $27, %%ymm6, %%ymm14\n\timul 296(%%rdi), %%r9\n\tvpsrlq $27, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tshrx %%r15, %%r9, %%rax\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\txor %%rax, %%r9\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tadd %%rdx, %%r10\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\tvpmullq %%ymm18, %%ymm0, %%ymm0\n\tshrx %%rsi, %%r10, %%rax\n\tvpmullq %%ymm18, %%ymm1, %%ymm1\n\tvpmullq %%ymm18, %%ymm2, %%ymm2\n\tvpmullq %%ymm18, %%ymm3, %%ymm3\n\txor %%rax, %%r10\n\tvpmullq %%ymm18, %%ymm4, %%ymm4\n\tvpmullq %%ymm18, %%ymm5, %%ymm5\n\timul 288(%%rdi), %%r10\n\tvpmullq %%ymm18, %%ymm6, %%ymm6\n\tvpmullq %%ymm18, %%ymm7, %%ymm7\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tshrx %%rbx, %%r10, %%rax\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tvpsrlq $31, %%ymm2, %%ymm10\n\txor %%rax, %%r10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\tvpsrlq $31, %%ymm4, %%ymm12\n\tvpsrlq $31, %%ymm5, %%ymm13\n\timul 296(%%rdi), %%r10\n\tvpsrlq $31, %%ymm6, %%ymm14\n\tvpsrlq $31, %%ymm7, %%ymm15\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tshrx %%r15, %%r10, %%rax\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\txor %%rax, %%r10\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tadd $1, %%rdx\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xy38(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 3 + 4];
    for (int j = 0; j < 8; ++j) _mm256_storeu_si256((__m256i *)(c + 4 * j), _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)));
    for (int i = 0; i < 3; ++i) c[32 + i] = mix(seed + i);
    c[35] = GOLDEN + 3; c[36] = C1; c[37] = C2; c[38] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tvpbroadcastq 280(%%rdi), %%ymm16\n\tvpbroadcastq 288(%%rdi), %%ymm17\n\tvpbroadcastq 296(%%rdi), %%ymm18\n\tvpbroadcastq 304(%%rdi), %%ymm19\n\tmov 280(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xy38 R_xy38 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tvmovdqu %%ymm4, 128(%%rdi)\n\tvmovdqu %%ymm5, 160(%%rdi)\n\tvmovdqu %%ymm6, 192(%%rdi)\n\tvmovdqu %%ymm7, 224(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "r10", "r15", "r8", "r9", "rax", "rbx", "rdx", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19");
    std::uint64_t s = 0;
    for (int k = 0; k < 35; ++k) s += c[k];
    return s;
}
#define R_xy38o0 "vpaddq %%ymm16, %%ymm0, %%ymm0\n\tvpaddq %%ymm16, %%ymm1, %%ymm1\n\tvpaddq %%ymm16, %%ymm2, %%ymm2\n\tvpaddq %%ymm16, %%ymm3, %%ymm3\n\tvpaddq %%ymm16, %%ymm4, %%ymm4\n\tvpaddq %%ymm16, %%ymm5, %%ymm5\n\tvpaddq %%ymm16, %%ymm6, %%ymm6\n\tvpaddq %%ymm16, %%ymm7, %%ymm7\n\tvpaddq %%ymm19, %%ymm16, %%ymm16\n\tadd %%rdx, %%r8\n\tadd %%rdx, %%r9\n\tadd %%rdx, %%r10\n\tadd $1, %%rdx\n\tvpsrlq $30, %%ymm0, %%ymm8\n\tvpsrlq $30, %%ymm1, %%ymm9\n\tvpsrlq $30, %%ymm2, %%ymm10\n\tvpsrlq $30, %%ymm3, %%ymm11\n\tvpsrlq $30, %%ymm4, %%ymm12\n\tvpsrlq $30, %%ymm5, %%ymm13\n\tvpsrlq $30, %%ymm6, %%ymm14\n\tvpsrlq $30, %%ymm7, %%ymm15\n\tshrx %%rsi, %%r8, %%rax\n\tshrx %%rsi, %%r9, %%r11\n\tshrx %%rsi, %%r10, %%r12\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\txor %%rax, %%r8\n\txor %%r11, %%r9\n\txor %%r12, %%r10\n\tvpmullq %%ymm17, %%ymm0, %%ymm0\n\tvpmullq %%ymm17, %%ymm1, %%ymm1\n\tvpmullq %%ymm17, %%ymm2, %%ymm2\n\tvpmullq %%ymm17, %%ymm3, %%ymm3\n\tvpmullq %%ymm17, %%ymm4, %%ymm4\n\tvpmullq %%ymm17, %%ymm5, %%ymm5\n\tvpmullq %%ymm17, %%ymm6, %%ymm6\n\tvpmullq %%ymm17, %%ymm7, %%ymm7\n\timul 288(%%rdi), %%r8\n\timul 288(%%rdi), %%r9\n\timul 288(%%rdi), %%r10\n\tvpsrlq $27, %%ymm0, %%ymm8\n\tvpsrlq $27, %%ymm1, %%ymm9\n\tvpsrlq $27, %%ymm2, %%ymm10\n\tvpsrlq $27, %%ymm3, %%ymm11\n\tvpsrlq $27, %%ymm4, %%ymm12\n\tvpsrlq $27, %%ymm5, %%ymm13\n\tvpsrlq $27, %%ymm6, %%ymm14\n\tvpsrlq $27, %%ymm7, %%ymm15\n\tshrx %%rbx, %%r8, %%rax\n\tshrx %%rbx, %%r9, %%r11\n\tshrx %%rbx, %%r10, %%r12\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\txor %%rax, %%r8\n\txor %%r11, %%r9\n\txor %%r12, %%r10\n\tvpmullq %%ymm18, %%ymm0, %%ymm0\n\tvpmullq %%ymm18, %%ymm1, %%ymm1\n\tvpmullq %%ymm18, %%ymm2, %%ymm2\n\tvpmullq %%ymm18, %%ymm3, %%ymm3\n\tvpmullq %%ymm18, %%ymm4, %%ymm4\n\tvpmullq %%ymm18, %%ymm5, %%ymm5\n\tvpmullq %%ymm18, %%ymm6, %%ymm6\n\tvpmullq %%ymm18, %%ymm7, %%ymm7\n\timul 296(%%rdi), %%r8\n\timul 296(%%rdi), %%r9\n\timul 296(%%rdi), %%r10\n\tvpsrlq $31, %%ymm0, %%ymm8\n\tvpsrlq $31, %%ymm1, %%ymm9\n\tvpsrlq $31, %%ymm2, %%ymm10\n\tvpsrlq $31, %%ymm3, %%ymm11\n\tvpsrlq $31, %%ymm4, %%ymm12\n\tvpsrlq $31, %%ymm5, %%ymm13\n\tvpsrlq $31, %%ymm6, %%ymm14\n\tvpsrlq $31, %%ymm7, %%ymm15\n\tshrx %%r15, %%r8, %%rax\n\tshrx %%r15, %%r9, %%r11\n\tshrx %%r15, %%r10, %%r12\n\tvpxorq %%ymm8, %%ymm0, %%ymm0\n\tvpxorq %%ymm9, %%ymm1, %%ymm1\n\tvpxorq %%ymm10, %%ymm2, %%ymm2\n\tvpxorq %%ymm11, %%ymm3, %%ymm3\n\tvpxorq %%ymm12, %%ymm4, %%ymm4\n\tvpxorq %%ymm13, %%ymm5, %%ymm5\n\tvpxorq %%ymm14, %%ymm6, %%ymm6\n\tvpxorq %%ymm15, %%ymm7, %%ymm7\n\txor %%rax, %%r8\n\txor %%r11, %%r9\n\txor %%r12, %%r10\n\t"
__attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), noinline)) static std::uint64_t xy38o0(std::uint32_t steps, std::uint64_t seed) {
    alignas(64) std::uint64_t c[32 + 3 + 4];
    for (int j = 0; j < 8; ++j) _mm256_storeu_si256((__m256i *)(c + 4 * j), _mm256_set_epi64x(mix(seed + 100 + j), mix(seed + 200 + j), mix(seed + 300 + j), mix(seed + 400 + j)));
    for (int i = 0; i < 3; ++i) c[32 + i] = mix(seed + i);
    c[35] = GOLDEN + 3; c[36] = C1; c[37] = C2; c[38] = 1;
    std::uint64_t n = steps / 2, *p = c;
    asm volatile("vmovdqu 0(%%rdi), %%ymm0\n\tvmovdqu 32(%%rdi), %%ymm1\n\tvmovdqu 64(%%rdi), %%ymm2\n\tvmovdqu 96(%%rdi), %%ymm3\n\tvmovdqu 128(%%rdi), %%ymm4\n\tvmovdqu 160(%%rdi), %%ymm5\n\tvmovdqu 192(%%rdi), %%ymm6\n\tvmovdqu 224(%%rdi), %%ymm7\n\tmov 256(%%rdi), %%r8\n\tmov 264(%%rdi), %%r9\n\tmov 272(%%rdi), %%r10\n\tvpbroadcastq 280(%%rdi), %%ymm16\n\tvpbroadcastq 288(%%rdi), %%ymm17\n\tvpbroadcastq 296(%%rdi), %%ymm18\n\tvpbroadcastq 304(%%rdi), %%ymm19\n\tmov 280(%%rdi), %%rdx\n\tmov $30, %%rsi\n\tmov $27, %%rbx\n\tmov $31, %%r15\n\t" "1:\n\t" R_xy38o0 R_xy38o0 "dec %%rcx\n\tjnz 1b\n\t" "vmovdqu %%ymm0, 0(%%rdi)\n\tvmovdqu %%ymm1, 32(%%rdi)\n\tvmovdqu %%ymm2, 64(%%rdi)\n\tvmovdqu %%ymm3, 96(%%rdi)\n\tvmovdqu %%ymm4, 128(%%rdi)\n\tvmovdqu %%ymm5, 160(%%rdi)\n\tvmovdqu %%ymm6, 192(%%rdi)\n\tvmovdqu %%ymm7, 224(%%rdi)\n\tmov %%r8, 256(%%rdi)\n\tmov %%r9, 264(%%rdi)\n\tmov %%r10, 272(%%rdi)\n\tvzeroupper\n\t"
                 : "+c"(n) : "D"(p) : "memory", "cc", "r10", "r11", "r12", "r15", "r8", "r9", "rax", "rbx", "rdx", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19");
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
                 : "+c"(n) : "D"(p) : "memory", "cc", "r10", "r11", "r12", "r15", "r8", "r9", "rax", "rbx", "rdx", "rsi", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19");
    std::uint64_t s = 0;
    for (int k = 0; k < 37; ++k) s += c[k];
    return s;
}

typedef std::uint64_t (*AF)(std::uint32_t, std::uint64_t);
static double run_agg(AF fn, int lanes, std::uint32_t steps, const std::vector<int> &cpus) {
  const int T = (int)cpus.size();
  std::atomic<int> go{0}, ready{0};
  std::vector<std::thread> th;
  for (int i = 0; i < T; ++i)
    th.emplace_back([&, i] {
      cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[i], &cs);
      pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
      ready.fetch_add(1);
      while (!go.load()) {}
      sink.fetch_add(fn(steps, 1234 + i));
    });
  while (ready.load() < T) {}
  auto a = std::chrono::steady_clock::now();
  go.store(1);
  for (auto &t : th) t.join();
  auto b = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::nano>(b - a).count() / ((double)T * steps * lanes);
}
int main() {
  std::vector<int> cpus;
  { cpu_set_t s; sched_getaffinity(0, sizeof s, &s); for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c); }
  std::printf("cpus %zu\n", cpus.size());
  std::vector<int> ev, od;
  for (size_t i = 0; i + 1 < cpus.size(); i += 2) { ev.push_back(cpus[i]); od.push_back(cpus[i + 1]); }
  if (ev.empty()) ev.push_back(cpus[0]);
  const u64 IT = std::getenv("SKIT") ? std::strtoull(std::getenv("SKIT"), nullptr, 10) : (1u << 23);
  { struct Ck { const char *nm; KF a, b; };
    const Ck cks[] = {{"x24o0", x24o0, prodq<2, 4>}, {"x22o0", x22o0, prodq<2, 2>}, {"x33o0", x33o0, prodq<3, 3>}, {"x04o0", x04o0, prodq<0, 4>},
                      {"x03o0", x03o0, prodq<0, 3>}, {"x14o0", x14o0, prodq<1, 4>}};
    int bad = 0; for (auto &c : cks) if (c.a(1000, 5) != c.b(1000, 5)) { ++bad; std::printf("ck mismatch %s\n", c.nm); }
    struct Ca { const char *nm; AF a, b; };
    const Ca cas[] = {{"xy38", xy38, k_al<3, 8, 4>}, {"xy38o0", xy38o0, k_al<3, 8, 4>}, {"xy58", xy58, k_al<5, 8, 4>}};
    for (auto &c : cas) if (c.a(1000, 5) != c.b(1000, 5)) { ++bad; std::printf("ck mismatch %s\n", c.nm); }
    std::printf("ck bad %d\n", bad); }
  struct Var { const char *nm; KF f; int lanes; };
  const Var t12[] = {{"p22", prodq<2, 2>, 10}, {"x22o0", x22o0, 10}, {"L22", lsy_2_2, 10}, {"p33", prodq<3, 3>, 15}, {"x33o0", x33o0, 15},
                     {"x24o0", x24o0, 18}, {"p04", prodq<0, 4>, 16}, {"x04o0", x04o0, 16}, {"p14", prodq<1, 4>, 17}, {"x14o0", x14o0, 17}};
  std::printf("T12 same kernel: A avg | B avg  lanes/ns per core\n");
  for (int rep = 0; rep < 2; ++rep) {
    for (auto &v : t12) {
      Res r = run(v.f, v.f, ev, od, IT, IT);
      std::printf("%-6s L%2d %.3f | %.3f  %.3f\n", v.nm, v.lanes, r.a_avg, r.b_avg, v.lanes / r.a_avg + v.lanes / r.b_avg);
      std::fflush(stdout);
    }
    std::printf("--\n");
  }
  struct Pr { const char *an; KF a; int al; const char *bn; KF b; int bl; };
  const Pr prs[] = {{"S1", kern_s<1>, 1, "-", nullptr, 0}, {"S1", kern_s<1>, 1, "p24", prodq<2, 4>, 18}, {"S1", kern_s<1>, 1, "x24o0", x24o0, 18},
                    {"S1", kern_s<1>, 1, "x04o0", x04o0, 16}, {"S1", kern_s<1>, 1, "p04", prodq<0, 4>, 16}, {"S1", kern_s<1>, 1, "x03o0", x03o0, 12},
                    {"S1", kern_s<1>, 1, "x14o0", x14o0, 17}, {"S2", kern_s<2>, 2, "x04o0", x04o0, 16}, {"S2", kern_s<2>, 2, "x24o0", x24o0, 18},
                    {"pS2Y2", prodq<2, 2>, 10, "x04o0", x04o0, 16}, {"x22o0", x22o0, 10, "x04o0", x04o0, 16}, {"LS1Y2", lsy_1_2, 9, "x04o0", x04o0, 16},
                    {"LY2", lsy_0_2, 8, "x04o0", x04o0, 16}, {"pS2Y2", prodq<2, 2>, 10, "x24o0", x24o0, 18}};
  std::printf("pairs: A avg | B avg   A lanes/ns + B lanes/ns per core\n");
  for (int rep = 0; rep < 2; ++rep) {
    for (auto &p : prs) {
      Res r = run(p.a, p.b, ev, od, IT, IT / 2);
      std::printf("%-6s L%2d %.3f | %-6s %.3f  %.3f\n", p.an, p.al, r.a_avg, p.bn, r.b_avg, p.al / r.a_avg + (p.b ? p.bl / r.b_avg : 0.0));
      std::fflush(stdout);
    }
    std::printf("--\n");
  }
  struct Ag { const char *nm; AF f; int lanes; };
  const Ag ags[] = {{"al S3V8", k_al<3, 8, 4>, 35}, {"xy38", xy38, 35}, {"xy38o0", xy38o0, 35}, {"xy58", xy58, 37}};
  std::printf("aligned T12 aggregate ns/lane-round\n");
  for (int rep = 0; rep < 3; ++rep) {
    for (auto &a : ags) std::printf("%-8s %.5f\n", a.nm, run_agg(a.f, a.lanes, 1u << 23, cpus));
    std::printf("--\n");
  }
  std::printf("sink %llu\n", (unsigned long long)sink.load());
}
