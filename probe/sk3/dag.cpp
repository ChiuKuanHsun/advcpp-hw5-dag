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

// one round; tv[k] = value that becomes ready k cycles after the round's add issues (k in 1,2,3,6,7,8,11,12,13)
template <class V, bool CP> AI typename V::T rnd(typename V::T x, typename V::T b, typename V::T m1, typename V::T m2, typename V::T dep, typename V::T *tv) {
  typedef typename V::T T;
  T s = V::add(x, b); tv[1] = s;
  T t = V::template shr<30>(s); tv[2] = t;
  if constexpr (CP) s = V::xr3(s, t, dep); else s = V::xr(s, t);
  tv[3] = s;
  s = V::mul(s, m1); tv[6] = s;
  t = V::template shr<27>(s); tv[7] = t;
  s = V::xr(s, t); tv[8] = s;
  s = V::mul(s, m2); tv[11] = s;
  t = V::template shr<31>(s); tv[12] = t;
  s = V::xr(s, t); tv[13] = s;
  return s;
}
// C chains; FREE: chain c starts c*D cycles late; CPL: chain c's first xor waits for chain c-1's tv[D+2] (same round)
template <class V, int C, int D, bool CPL> TGT __attribute__((noinline)) u64 kern(u64 iters, u64 seed) {
  typedef typename V::T T;
  T x[C], b[C], tv[C][14];
  T z = V::set1(0);
  asm volatile("" : "+v"(z));
  for (int c = 0; c < C; ++c) { x[c] = V::init(seed * 64 + 8 * c); b[c] = V::set1(GOLDEN + 3 * c); }
  if constexpr (!CPL && D > 0)
    for (int c = 1; c < C; ++c)
      for (int k = 0; k < c * D; ++k) x[c] = V::padd(x[c], z);
  T m1 = V::set1(C1), m2 = V::set1(C2), one = V::set1(1), two = V::set1(2);
  for (u64 it = 0; it < iters; ++it) {
    T b1[C];
#pragma GCC unroll 8
    for (int c = 0; c < C; ++c) b1[c] = V::add(b[c], one);
#pragma GCC unroll 8
    for (int c = 0; c < C; ++c) {
      if constexpr (CPL) { if (c == 0) x[c] = rnd<V, false>(x[c], b[c], m1, m2, z, tv[c]); else x[c] = rnd<V, true>(x[c], b[c], m1, m2, tv[c - 1][D + 2], tv[c]); }
      else x[c] = rnd<V, false>(x[c], b[c], m1, m2, z, tv[c]);
    }
#pragma GCC unroll 8
    for (int c = 0; c < C; ++c) {
      if constexpr (CPL) { if (c == 0) x[c] = rnd<V, false>(x[c], b1[c], m1, m2, z, tv[c]); else x[c] = rnd<V, true>(x[c], b1[c], m1, m2, tv[c - 1][D + 2], tv[c]); }
      else x[c] = rnd<V, false>(x[c], b1[c], m1, m2, z, tv[c]);
    }
#pragma GCC unroll 8
    for (int c = 0; c < C; ++c) b[c] = V::add(b[c], two);
  }
  u64 r = 0;
  for (int c = 0; c < C; ++c) r += V::fold(x[c]) * (2 * c + 1);
  return r;
}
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
struct Var { std::string nm; KF f; int lanes; };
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
#define F(V_, C_, D_) kern<V_, C_, D_, false>
#define P(V_, C_, D_) kern<V_, C_, D_, true>
int main() {
  std::vector<int> cpus;
  { cpu_set_t s; sched_getaffinity(0, sizeof s, &s); for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c); }
  std::printf("cpus %zu\n", cpus.size());
  std::vector<int> ev, od;
  for (size_t i = 0; i + 1 < cpus.size(); i += 2) { ev.push_back(cpus[i]); od.push_back(cpus[i + 1]); }
  if (ev.empty()) ev.push_back(cpus[0]);
  const u64 IT = std::getenv("SKIT") ? std::strtoull(std::getenv("SKIT"), nullptr, 10) : (1u << 23);
  std::vector<Var> vs = {
    {"Y1", F(VY, 1, 0), 4}, {"Z1", F(VZ, 1, 0), 8},
    {"Y2f0", F(VY, 2, 0), 8}, {"Y2f1", F(VY, 2, 1), 8}, {"Y2f2", F(VY, 2, 2), 8}, {"Y2f3", F(VY, 2, 3), 8}, {"Y2f4", F(VY, 2, 4), 8},
    {"Y2f5", F(VY, 2, 5), 8}, {"Y2f6", F(VY, 2, 6), 8}, {"Y2f7", F(VY, 2, 7), 8}, {"Y2f8", F(VY, 2, 8), 8}, {"Y2f9", F(VY, 2, 9), 8},
    {"Y2f10", F(VY, 2, 10), 8}, {"Y2f11", F(VY, 2, 11), 8}, {"Y2f12", F(VY, 2, 12), 8},
    {"Y2c1", P(VY, 2, 1), 8}, {"Y2c4", P(VY, 2, 4), 8}, {"Y2c5", P(VY, 2, 5), 8}, {"Y2c6", P(VY, 2, 6), 8},
    {"Y2c9", P(VY, 2, 9), 8}, {"Y2c10", P(VY, 2, 10), 8}, {"Y2c11", P(VY, 2, 11), 8},
    {"Y3f0", F(VY, 3, 0), 12}, {"Y3f4", F(VY, 3, 4), 12}, {"Y3f5", F(VY, 3, 5), 12}, {"Y3c4", P(VY, 3, 4), 12}, {"Y3c5", P(VY, 3, 5), 12},
    {"Y4f0", F(VY, 4, 0), 16}, {"Y4f3", F(VY, 4, 3), 16}, {"Y4c4", P(VY, 4, 4), 16}, {"Y4c1", P(VY, 4, 1), 16},
    {"S1", kern_s<1>, 1}, {"S2f0", kern_s<2, 0>, 2}, {"S2f3", kern_s<2, 3>, 2}, {"S2f5", kern_s<2, 5>, 2}, {"S2f6", kern_s<2, 6>, 2},
    {"S3f0", kern_s<3, 0>, 3}, {"S3f4", kern_s<3, 4>, 3}, {"S3f5", kern_s<3, 5>, 3},
    {"Z2f0", F(VZ, 2, 0), 16}, {"Z2f6", F(VZ, 2, 6), 16}, {"Z2c4", P(VZ, 2, 4), 16}, {"Z2c5", P(VZ, 2, 5), 16}, {"Z2c6", P(VZ, 2, 6), 16},
  };
  std::printf("T6 (one thread per core): ns/round avg max  lanes/ns per core  checksum\n");
  std::vector<double> best(vs.size(), 1e9);
  for (int rep = 0; rep < 2; ++rep) {
    for (size_t i = 0; i < vs.size(); ++i) {
      Res r = run(vs[i].f, nullptr, ev, od, IT);
      best[i] = std::min(best[i], r.a_avg);
      std::printf("%-6s L%2d %.3f %.3f %.2f %016llx\n", vs[i].nm.c_str(), vs[i].lanes, r.a_avg, r.a_max, vs[i].lanes / r.a_avg, (unsigned long long)r.ck);
      std::fflush(stdout);
    }
    std::printf("--\n");
  }
  auto pick = [&](const char *pfx) { int bi = -1; for (size_t i = 0; i < vs.size(); ++i) if (vs[i].nm.rfind(pfx, 0) == 0 && (bi < 0 || best[i] < best[bi])) bi = (int)i; return bi; };
  int iy2 = pick("Y2"), iy3 = pick("Y3");
  std::printf("best: %s %s\n", vs[iy2].nm.c_str(), vs[iy3].nm.c_str());
  struct PV { int vi; KF fb; const char *bn; int bl; };
  std::vector<PV> pv = {{0, F(VY, 1, 0), "Y1", 4}, {0, kern_s<1>, "S1", 1}, {2, kern_s<1>, "S1", 1}, {iy2, kern_s<1>, "S1", 1},
                        {iy2, kern_s<2>, "S2", 2}, {iy3, kern_s<1>, "S1", 1}, {iy3, kern_s<2>, "S2", 2}, {iy2, F(VY, 1, 0), "Y1", 4}};
  std::printf("pairs (A thread | sibling): A avg max | B avg max | lanes/ns per core\n");
  for (int rep = 0; rep < 2; ++rep) {
    for (auto &p : pv) {
      Res r = run(vs[p.vi].f, p.fb, ev, od, IT);
      std::printf("%-6s|%s L%2d %.3f %.3f | %.3f %.3f  %.2f\n", vs[p.vi].nm.c_str(), p.bn, vs[p.vi].lanes + p.bl, r.a_avg, r.a_max, r.b_avg, r.b_max,
                  vs[p.vi].lanes / r.a_avg + p.bl / r.b_avg);
      std::fflush(stdout);
    }
    std::printf("--\n");
  }
  std::printf("sink %llu\n", (unsigned long long)sink.load());
}
