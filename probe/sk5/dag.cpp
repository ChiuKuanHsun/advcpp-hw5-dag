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
static Res run(KF fa, KF fb, const std::vector<int> &ca, const std::vector<int> &cb, u64 iters) {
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
      u64 r = i < na ? fa(iters, 77) : fb(iters, 99 + i);
      auto b = std::chrono::steady_clock::now();
      ns[i] = std::chrono::duration<double, std::nano>(b - a).count() / (2.0 * iters);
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
TGT __attribute__((noinline)) u64 lsy_0_3(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), x2 = VY::init(seed * 64 + 8 * 2), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), b2 = VY::set1(GOLDEN + 3 * 2), t0, t1, t2;
  u64 sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [x2] "+v"(x2), [b0] "+v"(b0), [b1] "+v"(b1), [b2] "+v"(b2), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + VY::fold(x2) * 5;
}
TGT __attribute__((noinline)) u64 lsy_1_3(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), x2 = VY::init(seed * 64 + 8 * 2), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), b2 = VY::set1(GOLDEN + 3 * 2), t0, t1, t2;
  u64 sx0 = mix(seed * 64 + 100 + 0), sb0 = GOLDEN + 5 * 0, st0, sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [x2] "+v"(x2), [b0] "+v"(b0), [b1] "+v"(b1), [b2] "+v"(b2), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + VY::fold(x2) * 5 + sx0 * 7;
}
TGT __attribute__((noinline)) u64 lsy_2_3(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), x2 = VY::init(seed * 64 + 8 * 2), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), b2 = VY::set1(GOLDEN + 3 * 2), t0, t1, t2;
  u64 sx0 = mix(seed * 64 + 100 + 0), sx1 = mix(seed * 64 + 100 + 1), sb0 = GOLDEN + 5 * 0, sb1 = GOLDEN + 5 * 1, st0, st1, sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "add %[sb1], %[sx1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "add $1, %[sb0]\n\t"
      "add $1, %[sb1]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $30, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "imul %[sm1], %[sx1]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $27, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "imul %[sm2], %[sx1]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $31, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "add %[sb1], %[sx1]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "add $1, %[sb0]\n\t"
      "add $1, %[sb1]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $30, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "imul %[sm1], %[sx1]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $27, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "imul %[sm2], %[sx1]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "mov %[sx1], %[st1]\n\t" "shr $31, %[st1]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "xor %[st1], %[sx1]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [x2] "+v"(x2), [b0] "+v"(b0), [b1] "+v"(b1), [b2] "+v"(b2), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [sx0] "+r"(sx0), [sx1] "+r"(sx1), [sb0] "+r"(sb0), [sb1] "+r"(sb1), [st0] "=&r"(st0), [st1] "=&r"(st1)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + VY::fold(x2) * 5 + sx0 * 7 + sx1 * 9;
}
TGT __attribute__((noinline)) u64 lsy_0_4(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), x2 = VY::init(seed * 64 + 8 * 2), x3 = VY::init(seed * 64 + 8 * 3), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), b2 = VY::set1(GOLDEN + 3 * 2), b3 = VY::set1(GOLDEN + 3 * 3), t0, t1, t2, t3;
  u64 sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[b3], %[x3], %[x3]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "vpaddq %[one], %[b3], %[b3]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpsrlq $30, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x3], %[x3]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpsrlq $27, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x3], %[x3]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpsrlq $31, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[b3], %[x3], %[x3]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "vpaddq %[one], %[b3], %[b3]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpsrlq $30, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x3], %[x3]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpsrlq $27, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x3], %[x3]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpsrlq $31, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [x2] "+v"(x2), [x3] "+v"(x3), [b0] "+v"(b0), [b1] "+v"(b1), [b2] "+v"(b2), [b3] "+v"(b3), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + VY::fold(x2) * 5 + VY::fold(x3) * 7;
}
TGT __attribute__((noinline)) u64 lsy_1_4(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), x2 = VY::init(seed * 64 + 8 * 2), x3 = VY::init(seed * 64 + 8 * 3), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), b2 = VY::set1(GOLDEN + 3 * 2), b3 = VY::set1(GOLDEN + 3 * 3), t0, t1, t2, t3;
  u64 sx0 = mix(seed * 64 + 100 + 0), sb0 = GOLDEN + 5 * 0, st0, sm1 = C1, sm2 = C2;
  asm volatile("" : "+r"(sm1), "+r"(sm2));
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[b3], %[x3], %[x3]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "vpaddq %[one], %[b3], %[b3]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpsrlq $30, %[x3], %[t3]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x3], %[x3]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpsrlq $27, %[x3], %[t3]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x3], %[x3]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpsrlq $31, %[x3], %[t3]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[b3], %[x3], %[x3]\n\t"
      "add %[sb0], %[sx0]\n\t"
      "vpaddq %[one], %[b0], %[b0]\n\t"
      "vpaddq %[one], %[b1], %[b1]\n\t"
      "vpaddq %[one], %[b2], %[b2]\n\t"
      "vpaddq %[one], %[b3], %[b3]\n\t"
      "add $1, %[sb0]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpsrlq $30, %[x3], %[t3]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $30, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x3], %[x3]\n\t"
      "imul %[sm1], %[sx0]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpsrlq $27, %[x3], %[t3]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $27, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "xor %[st0], %[sx0]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x3], %[x3]\n\t"
      "imul %[sm2], %[sx0]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpsrlq $31, %[x3], %[t3]\n\t"
      "mov %[sx0], %[st0]\n\t" "shr $31, %[st0]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "xor %[st0], %[sx0]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [x2] "+v"(x2), [x3] "+v"(x3), [b0] "+v"(b0), [b1] "+v"(b1), [b2] "+v"(b2), [b3] "+v"(b3), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3), [sx0] "+r"(sx0), [sb0] "+r"(sb0), [st0] "=&r"(st0)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [sm1] "r"(sm1), [sm2] "r"(sm2) : "cc");
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + VY::fold(x2) * 5 + VY::fold(x3) * 7 + sx0 * 7;
}
TGT __attribute__((noinline)) u64 ly1(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), b0 = VY::set1(GOLDEN + 3 * 0), t0, c0;
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1), two = VY::set1(2);
  for (u64 it = 0; it < iters; ++it)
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
  return VY::fold(x0) * 1;
}
TGT __attribute__((noinline)) u64 ly2(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), t0, t1, c0, c1;
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1), two = VY::set1(2);
  for (u64 it = 0; it < iters; ++it)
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
  return VY::fold(x0) * 1 + VY::fold(x1) * 3;
}
TGT __attribute__((noinline)) u64 ly3(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), x2 = VY::init(seed * 64 + 8 * 2), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), b2 = VY::set1(GOLDEN + 3 * 2), t0, t1, t2, c0, c1, c2;
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1), two = VY::set1(2);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[one], %[b0], %[c0]\n\t"
      "vpaddq %[one], %[b1], %[c1]\n\t"
      "vpaddq %[one], %[b2], %[c2]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpaddq %[c0], %[x0], %[x0]\n\t"
      "vpaddq %[c1], %[x1], %[x1]\n\t"
      "vpaddq %[c2], %[x2], %[x2]\n\t"
      "vpaddq %[two], %[b0], %[b0]\n\t"
      "vpaddq %[two], %[b1], %[b1]\n\t"
      "vpaddq %[two], %[b2], %[b2]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [x2] "+v"(x2), [b0] "+v"(b0), [b1] "+v"(b1), [b2] "+v"(b2), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [c0] "=&v"(c0), [c1] "=&v"(c1), [c2] "=&v"(c2)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [two] "v"(two));
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + VY::fold(x2) * 5;
}
TGT __attribute__((noinline)) u64 ly4(u64 iters, u64 seed) {
  __m256i x0 = VY::init(seed * 64 + 8 * 0), x1 = VY::init(seed * 64 + 8 * 1), x2 = VY::init(seed * 64 + 8 * 2), x3 = VY::init(seed * 64 + 8 * 3), b0 = VY::set1(GOLDEN + 3 * 0), b1 = VY::set1(GOLDEN + 3 * 1), b2 = VY::set1(GOLDEN + 3 * 2), b3 = VY::set1(GOLDEN + 3 * 3), t0, t1, t2, t3, c0, c1, c2, c3;
  const __m256i m1 = VY::set1(C1), m2 = VY::set1(C2), one = VY::set1(1), two = VY::set1(2);
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "vpaddq %[b0], %[x0], %[x0]\n\t"
      "vpaddq %[b1], %[x1], %[x1]\n\t"
      "vpaddq %[b2], %[x2], %[x2]\n\t"
      "vpaddq %[b3], %[x3], %[x3]\n\t"
      "vpaddq %[one], %[b0], %[c0]\n\t"
      "vpaddq %[one], %[b1], %[c1]\n\t"
      "vpaddq %[one], %[b2], %[c2]\n\t"
      "vpaddq %[one], %[b3], %[c3]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpsrlq $30, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x3], %[x3]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpsrlq $27, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x3], %[x3]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpsrlq $31, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpaddq %[c0], %[x0], %[x0]\n\t"
      "vpaddq %[c1], %[x1], %[x1]\n\t"
      "vpaddq %[c2], %[x2], %[x2]\n\t"
      "vpaddq %[c3], %[x3], %[x3]\n\t"
      "vpaddq %[two], %[b0], %[b0]\n\t"
      "vpaddq %[two], %[b1], %[b1]\n\t"
      "vpaddq %[two], %[b2], %[b2]\n\t"
      "vpaddq %[two], %[b3], %[b3]\n\t"
      "vpsrlq $30, %[x0], %[t0]\n\t"
      "vpsrlq $30, %[x1], %[t1]\n\t"
      "vpsrlq $30, %[x2], %[t2]\n\t"
      "vpsrlq $30, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m1], %[x0], %[x0]\n\t"
      "vpmullq %[m1], %[x1], %[x1]\n\t"
      "vpmullq %[m1], %[x2], %[x2]\n\t"
      "vpmullq %[m1], %[x3], %[x3]\n\t"
      "vpsrlq $27, %[x0], %[t0]\n\t"
      "vpsrlq $27, %[x1], %[t1]\n\t"
      "vpsrlq $27, %[x2], %[t2]\n\t"
      "vpsrlq $27, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      "vpmullq %[m2], %[x0], %[x0]\n\t"
      "vpmullq %[m2], %[x1], %[x1]\n\t"
      "vpmullq %[m2], %[x2], %[x2]\n\t"
      "vpmullq %[m2], %[x3], %[x3]\n\t"
      "vpsrlq $31, %[x0], %[t0]\n\t"
      "vpsrlq $31, %[x1], %[t1]\n\t"
      "vpsrlq $31, %[x2], %[t2]\n\t"
      "vpsrlq $31, %[x3], %[t3]\n\t"
      "vpxor %[t0], %[x0], %[x0]\n\t"
      "vpxor %[t1], %[x1], %[x1]\n\t"
      "vpxor %[t2], %[x2], %[x2]\n\t"
      "vpxor %[t3], %[x3], %[x3]\n\t"
      : [x0] "+v"(x0), [x1] "+v"(x1), [x2] "+v"(x2), [x3] "+v"(x3), [b0] "+v"(b0), [b1] "+v"(b1), [b2] "+v"(b2), [b3] "+v"(b3), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3), [c0] "=&v"(c0), [c1] "=&v"(c1), [c2] "=&v"(c2), [c3] "=&v"(c3)
      : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [two] "v"(two));
  return VY::fold(x0) * 1 + VY::fold(x1) * 3 + VY::fold(x2) * 5 + VY::fold(x3) * 7;
}
TGT __attribute__((noinline)) u64 ls1(u64 iters, u64 seed) {
  u64 x0 = mix(seed * 64 + 0), b0 = GOLDEN + 5 * 0, t0;
  u64 c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "add %[b0], %[x0]\n\t"
      "add $1, %[b0]\n\t"
      "shrx %[c30], %[x0], %[t0]\n\t"
      "xor %[t0], %[x0]\n\t"
      "imul %[m1], %[x0]\n\t"
      "shrx %[c27], %[x0], %[t0]\n\t"
      "xor %[t0], %[x0]\n\t"
      "imul %[m2], %[x0]\n\t"
      "shrx %[c31], %[x0], %[t0]\n\t"
      "xor %[t0], %[x0]\n\t"
      "add %[b0], %[x0]\n\t"
      "add $1, %[b0]\n\t"
      "shrx %[c30], %[x0], %[t0]\n\t"
      "xor %[t0], %[x0]\n\t"
      "imul %[m1], %[x0]\n\t"
      "shrx %[c27], %[x0], %[t0]\n\t"
      "xor %[t0], %[x0]\n\t"
      "imul %[m2], %[x0]\n\t"
      "shrx %[c31], %[x0], %[t0]\n\t"
      "xor %[t0], %[x0]\n\t"
      : [x0] "+r"(x0), [b0] "+r"(b0), [t0] "=&r"(t0)
      : [c30] "r"(c30), [c27] "r"(c27), [c31] "r"(c31), [m1] "r"(m1), [m2] "r"(m2) : "cc");
  return x0;
}
TGT __attribute__((noinline)) u64 ls2(u64 iters, u64 seed) {
  u64 x0 = mix(seed * 64 + 0), x1 = mix(seed * 64 + 1), b0 = GOLDEN + 5 * 0, b1 = GOLDEN + 5 * 1, t0, t1;
  u64 c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "add %[b0], %[x0]\n\t"
      "add %[b1], %[x1]\n\t"
      "add $1, %[b0]\n\t"
      "add $1, %[b1]\n\t"
      "shrx %[c30], %[x0], %[t0]\n\t"
      "shrx %[c30], %[x1], %[t1]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "imul %[m1], %[x0]\n\t"
      "imul %[m1], %[x1]\n\t"
      "shrx %[c27], %[x0], %[t0]\n\t"
      "shrx %[c27], %[x1], %[t1]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "imul %[m2], %[x0]\n\t"
      "imul %[m2], %[x1]\n\t"
      "shrx %[c31], %[x0], %[t0]\n\t"
      "shrx %[c31], %[x1], %[t1]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "add %[b0], %[x0]\n\t"
      "add %[b1], %[x1]\n\t"
      "add $1, %[b0]\n\t"
      "add $1, %[b1]\n\t"
      "shrx %[c30], %[x0], %[t0]\n\t"
      "shrx %[c30], %[x1], %[t1]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "imul %[m1], %[x0]\n\t"
      "imul %[m1], %[x1]\n\t"
      "shrx %[c27], %[x0], %[t0]\n\t"
      "shrx %[c27], %[x1], %[t1]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "imul %[m2], %[x0]\n\t"
      "imul %[m2], %[x1]\n\t"
      "shrx %[c31], %[x0], %[t0]\n\t"
      "shrx %[c31], %[x1], %[t1]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      : [x0] "+r"(x0), [x1] "+r"(x1), [b0] "+r"(b0), [b1] "+r"(b1), [t0] "=&r"(t0), [t1] "=&r"(t1)
      : [c30] "r"(c30), [c27] "r"(c27), [c31] "r"(c31), [m1] "r"(m1), [m2] "r"(m2) : "cc");
  return x0 + x1;
}
TGT __attribute__((noinline)) u64 ls3(u64 iters, u64 seed) {
  u64 x0 = mix(seed * 64 + 0), x1 = mix(seed * 64 + 1), x2 = mix(seed * 64 + 2), b0 = GOLDEN + 5 * 0, b1 = GOLDEN + 5 * 1, b2 = GOLDEN + 5 * 2, t0, t1, t2;
  u64 c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
  for (u64 it = 0; it < iters; ++it)
    asm volatile(
      "add %[b0], %[x0]\n\t"
      "add %[b1], %[x1]\n\t"
      "add %[b2], %[x2]\n\t"
      "add $1, %[b0]\n\t"
      "add $1, %[b1]\n\t"
      "add $1, %[b2]\n\t"
      "shrx %[c30], %[x0], %[t0]\n\t"
      "shrx %[c30], %[x1], %[t1]\n\t"
      "shrx %[c30], %[x2], %[t2]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "xor %[t2], %[x2]\n\t"
      "imul %[m1], %[x0]\n\t"
      "imul %[m1], %[x1]\n\t"
      "imul %[m1], %[x2]\n\t"
      "shrx %[c27], %[x0], %[t0]\n\t"
      "shrx %[c27], %[x1], %[t1]\n\t"
      "shrx %[c27], %[x2], %[t2]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "xor %[t2], %[x2]\n\t"
      "imul %[m2], %[x0]\n\t"
      "imul %[m2], %[x1]\n\t"
      "imul %[m2], %[x2]\n\t"
      "shrx %[c31], %[x0], %[t0]\n\t"
      "shrx %[c31], %[x1], %[t1]\n\t"
      "shrx %[c31], %[x2], %[t2]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "xor %[t2], %[x2]\n\t"
      "add %[b0], %[x0]\n\t"
      "add %[b1], %[x1]\n\t"
      "add %[b2], %[x2]\n\t"
      "add $1, %[b0]\n\t"
      "add $1, %[b1]\n\t"
      "add $1, %[b2]\n\t"
      "shrx %[c30], %[x0], %[t0]\n\t"
      "shrx %[c30], %[x1], %[t1]\n\t"
      "shrx %[c30], %[x2], %[t2]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "xor %[t2], %[x2]\n\t"
      "imul %[m1], %[x0]\n\t"
      "imul %[m1], %[x1]\n\t"
      "imul %[m1], %[x2]\n\t"
      "shrx %[c27], %[x0], %[t0]\n\t"
      "shrx %[c27], %[x1], %[t1]\n\t"
      "shrx %[c27], %[x2], %[t2]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "xor %[t2], %[x2]\n\t"
      "imul %[m2], %[x0]\n\t"
      "imul %[m2], %[x1]\n\t"
      "imul %[m2], %[x2]\n\t"
      "shrx %[c31], %[x0], %[t0]\n\t"
      "shrx %[c31], %[x1], %[t1]\n\t"
      "shrx %[c31], %[x2], %[t2]\n\t"
      "xor %[t0], %[x0]\n\t"
      "xor %[t1], %[x1]\n\t"
      "xor %[t2], %[x2]\n\t"
      : [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2), [b0] "+r"(b0), [b1] "+r"(b1), [b2] "+r"(b2), [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
      : [c30] "r"(c30), [c27] "r"(c27), [c31] "r"(c31), [m1] "r"(m1), [m2] "r"(m2) : "cc");
  return x0 + x1 + x2;
}

int main() {
  std::vector<int> cpus;
  { cpu_set_t s; sched_getaffinity(0, sizeof s, &s); for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c); }
  std::printf("cpus %zu\n", cpus.size());
  std::vector<int> ev, od;
  for (size_t i = 0; i + 1 < cpus.size(); i += 2) { ev.push_back(cpus[i]); od.push_back(cpus[i + 1]); }
  if (ev.empty()) ev.push_back(cpus[0]);
  const u64 IT = std::getenv("SKIT") ? std::strtoull(std::getenv("SKIT"), nullptr, 10) : (1u << 22);
  struct Var { const char *nm; KF f; int lanes; };
#define PL(S_, V_) {"p" #S_ #V_, prodq<S_, V_>, S_ + 4 * V_}, {"L" #S_ #V_, lsy_##S_##_##V_, S_ + 4 * V_}
  std::vector<Var> vs = {PL(0, 1), PL(1, 1), PL(2, 1), PL(0, 2), PL(1, 2), PL(2, 2), PL(0, 3), PL(1, 3), PL(2, 3), PL(0, 4), PL(1, 4),
                         {"k2Y3", kern<VY, 0, 4, 8>, 12}, {"LY2c", ly2, 8}};
  { u64 it = 1000; int bad = 0;
    for (size_t i = 0; i + 2 < vs.size(); i += 2) if (vs[i].f(it, 5) != vs[i + 1].f(it, 5)) { ++bad; std::printf("ck mismatch %s\n", vs[i].nm); }
    std::printf("ck bad %d\n", bad); }
  for (int mode = 0; mode < 2; ++mode) {
    std::printf(mode ? "T12 (both siblings same kernel): A avg max | B avg  lanes/ns per core\n" : "T6 solo: avg max  lanes/ns\n");
    for (int rep = 0; rep < 2; ++rep) {
      for (auto &v : vs) {
        Res r = run(v.f, mode ? v.f : nullptr, ev, od, IT);
        if (mode) std::printf("%-5s L%2d %.3f %.3f | %.3f  %.2f\n", v.nm, v.lanes, r.a_avg, r.a_max, r.b_avg, v.lanes / r.a_avg + v.lanes / r.b_avg);
        else std::printf("%-5s L%2d %.3f %.3f  %.2f\n", v.nm, v.lanes, r.a_avg, r.a_max, v.lanes / r.a_avg);
        std::fflush(stdout);
      }
      std::printf("--\n");
    }
  }
  std::printf("sink %llu\n", (unsigned long long)sink.load());
}
