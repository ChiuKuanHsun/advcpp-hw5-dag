// sk2: phase-skew micro-benchmark for the latency regime (judge = Zen 4, 6 cores x 2 SMT).
// C independent mix chains per thread (ymm = 4 lanes, zmm = 8 lanes per chain). The loop body holds 2 rounds
// (18 ops) of every chain; chain c is program-ordered D_c ops ahead of chain 0 ("lead"). Question: does a fixed
// phase offset between chains stop them from colliding on FP01 (vpmullq) / FP23 (vpsrlq) and lower ns/round?
// Output: ns per round per chain (avg / max over threads). T6 = one thread per core, siblings idle.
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
#pragma GCC target("avx512f,avx512dq,avx512vl,bmi2")
typedef std::uint64_t u64;
static constexpr u64 GOLDEN = 0x9E3779B97F4A7C15ULL, C1 = 0xBF58476D1CE4E5B9ULL, C2 = 0x94D049BB133111EBULL;
static inline u64 mix(u64 x) { x = (x ^ (x >> 30)) * C1; x = (x ^ (x >> 27)) * C2; return x ^ (x >> 31); }
#define TGT __attribute__((target("avx512f,avx512dq,avx512vl,bmi2")))
#define AI __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"), always_inline)) inline

struct VY { typedef __m256i T; static AI T set1(u64 a) { return _mm256_set1_epi64x(a); }
  static AI T add(T a, T b) { return _mm256_add_epi64(a, b); } static AI T xr(T a, T b) { return _mm256_xor_si256(a, b); }
  static AI T mul(T a, T b) { return _mm256_mullo_epi64(a, b); }
  template <int K> static AI T shr(T a) { return _mm256_srli_epi64(a, K); }
  static AI T init(u64 s) { return _mm256_set_epi64x(mix(s), mix(s + 1), mix(s + 2), mix(s + 3)); }
  static AI u64 fold(T a) { alignas(32) u64 t[4]; _mm256_store_si256((T *)t, a); return t[0] ^ t[1] ^ t[2] ^ t[3]; }
  static constexpr int W = 4; };
struct VZ { typedef __m512i T; static AI T set1(u64 a) { return _mm512_set1_epi64(a); }
  static AI T add(T a, T b) { return _mm512_add_epi64(a, b); } static AI T xr(T a, T b) { return _mm512_xor_si512(a, b); }
  static AI T mul(T a, T b) { return _mm512_mullo_epi64(a, b); }
  template <int K> static AI T shr(T a) { return _mm512_srli_epi64(a, K); }
  static AI T init(u64 s) { return _mm512_set_epi64(mix(s), mix(s + 1), mix(s + 2), mix(s + 3), mix(s + 4), mix(s + 5), mix(s + 6), mix(s + 7)); }
  static AI u64 fold(T a) { alignas(64) u64 t[8]; _mm512_store_si512(t, a); u64 r = 0; for (int i = 0; i < 8; ++i) r ^= t[i]; return r; }
  static constexpr int W = 8; };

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
// aligned: all chains share one b (no per-chain b update) - the wave/cohort kernels' situation
template <class V, int C> TGT __attribute__((noinline)) u64 kern_al(u64 iters, u64 seed) {
  typename V::T x[C];
  for (int c = 0; c < C; ++c) x[c] = V::init(seed * 64 + 8 * c);
  typename V::T m1 = V::set1(C1), m2 = V::set1(C2), one = V::set1(1), two = V::set1(2), b = V::set1(GOLDEN);
  for (u64 it = 0; it < iters; ++it) {
    typename V::T b1 = V::add(b, one);
#pragma GCC unroll 8
    for (int c = 0; c < C; ++c) { typename V::T s = V::add(x[c], b); s = V::xr(s, V::template shr<30>(s)); s = V::mul(s, m1); s = V::xr(s, V::template shr<27>(s)); s = V::mul(s, m2); x[c] = V::xr(s, V::template shr<31>(s)); }
#pragma GCC unroll 8
    for (int c = 0; c < C; ++c) { typename V::T s = V::add(x[c], b1); s = V::xr(s, V::template shr<30>(s)); s = V::mul(s, m1); s = V::xr(s, V::template shr<27>(s)); s = V::mul(s, m2); x[c] = V::xr(s, V::template shr<31>(s)); }
    b = V::add(b, two);
  }
  u64 r = 0;
  for (int c = 0; c < C; ++c) r += V::fold(x[c]);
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
static inline __attribute__((always_inline)) u64 mix_shrx(u64 x, u64 c30, u64 c27, u64 c31, u64 m1, u64 m2) {
  u64 t;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c30)); x = (x ^ t) * m1;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c27)); x = (x ^ t) * m2;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c31)); return x ^ t;
}
template <int N> TGT __attribute__((noinline)) u64 kern_s(u64 iters, u64 seed) {
  u64 x[N], b[N];
  for (int i = 0; i < N; ++i) { x[i] = mix(seed * 64 + i); b[i] = GOLDEN + 5 * i; }
  u64 c30 = 30, c27 = 27, c31 = 31, m1 = C1, m2 = C2;
  asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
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
// run: thread i runs fa on cpu ca[i]; optional fb on cpu cb[i] (pair). returns avg/max ns per round of A and B
struct Res { double a_avg, a_max, b_avg, b_max; };
static Res run(KF fa, KF fb, const std::vector<int> &ca, const std::vector<int> &cb, u64 iters) {
  const int na = (int)ca.size(), nb = fb ? (int)cb.size() : 0, n = na + nb;
  std::vector<double> ns(n);
  std::atomic<int> ready{0}, go{0}, doneA{0};
  std::vector<std::thread> th;
  for (int i = 0; i < n; ++i)
    th.emplace_back([&, i] {
      cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(i < na ? ca[i] : cb[i - na], &cs);
      pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
      ready.fetch_add(1);
      while (!go.load(std::memory_order_acquire)) {}
      auto a = std::chrono::steady_clock::now();
      u64 r;
      if (i < na) { r = fa(iters, 77 + i); }
      else { // B side keeps running until all A threads are done (so A always sees a busy sibling); timed on first iters
        r = fb(iters, 99 + i);
      }
      auto b = std::chrono::steady_clock::now();
      ns[i] = std::chrono::duration<double, std::nano>(b - a).count() / (2.0 * iters);
      if (i < na) doneA.fetch_add(1);
      else while (doneA.load() < na) r += fb(iters / 16 + 1, r);
      sink.fetch_add(r);
    });
  while (ready.load() < n) {}
  go.store(1, std::memory_order_release);
  for (auto &t : th) t.join();
  Res R{0, 0, 0, 0};
  for (int i = 0; i < na; ++i) { R.a_avg += ns[i] / na; R.a_max = std::max(R.a_max, ns[i]); }
  for (int i = na; i < n; ++i) { R.b_avg += ns[i] / nb; R.b_max = std::max(R.b_max, ns[i]); }
  return R;
}
#define K(V_, ...) kern<V_, __VA_ARGS__>
int main() {
  std::vector<int> cpus;
  { cpu_set_t s; sched_getaffinity(0, sizeof s, &s); for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c); }
  std::printf("cpus %zu\n", cpus.size());
  std::vector<int> ev, od;
  for (size_t i = 0; i + 1 < cpus.size(); i += 2) { ev.push_back(cpus[i]); od.push_back(cpus[i + 1]); }
  const u64 IT = std::getenv("SKIT") ? std::strtoull(std::getenv("SKIT"), nullptr, 10) : (1u << 23); // 2^24 rounds per chain per variant (~45-60 ms)
  std::vector<Var> vs = {
    {"Y1", K(VY, 0), 4}, {"Z1", K(VZ, 0), 8}, {"Z1u2cp", kern_z1u2, 8},
    {"Y2_00", K(VY, 0, 0), 8}, {"Y2_02", K(VY, 0, 2), 8}, {"Y2_03", K(VY, 0, 3), 8}, {"Y2_04", K(VY, 0, 4), 8},
    {"Y2_05", K(VY, 0, 5), 8}, {"Y2_06", K(VY, 0, 6), 8}, {"Y2_09", K(VY, 0, 9), 8},
    {"Y3_000", K(VY, 0, 0, 0), 12}, {"Y3_036", K(VY, 0, 3, 6), 12}, {"Y3_024", K(VY, 0, 2, 4), 12}, {"Y3_048", K(VY, 0, 4, 8), 12},
    {"Y4_0000", K(VY, 0, 0, 0, 0), 16}, {"Y4_0246", K(VY, 0, 2, 4, 6), 16}, {"Y4_0044", K(VY, 0, 0, 4, 4), 16}, {"Y4_0369", K(VY, 0, 3, 6, 9), 16},
    {"Z2_00", K(VZ, 0, 0), 16}, {"Z2_02", K(VZ, 0, 2), 16}, {"Z2_03", K(VZ, 0, 3), 16}, {"Z2_04", K(VZ, 0, 4), 16},
    {"Z2_05", K(VZ, 0, 5), 16}, {"Z2_06", K(VZ, 0, 6), 16},
    {"Z3_000", K(VZ, 0, 0, 0), 24}, {"Z3_036", K(VZ, 0, 3, 6), 24},
    {"Y2al", kern_al<VY, 2>, 8}, {"Y3al", kern_al<VY, 3>, 12}, {"Y4al", kern_al<VY, 4>, 16}, {"Z2al", kern_al<VZ, 2>, 16},
  };
  std::printf("T6 (one thread per core): ns/round avg max, lanes/ns per core\n");
  std::vector<double> best(vs.size(), 1e9);
  for (int rep = 0; rep < 2; ++rep) {
    for (size_t i = 0; i < vs.size(); ++i) {
      Res r = run(vs[i].f, nullptr, ev, od, IT);
      best[i] = std::min(best[i], r.a_avg);
      std::printf("%-9s L%2d %.3f %.3f  %.2f\n", vs[i].nm.c_str(), vs[i].lanes, r.a_avg, r.a_max, vs[i].lanes / r.a_avg);
      std::fflush(stdout);
    }
    std::printf("--\n");
  }
  // pairs: pick best Y2*, Y3*, Z2* (by T6 avg) and run with S1/S2 on the sibling
  auto pick = [&](const char *pfx) { int bi = -1; for (size_t i = 0; i < vs.size(); ++i) if (vs[i].nm.rfind(pfx, 0) == 0 && vs[i].nm.find("al") == std::string::npos && (bi < 0 || best[i] < best[bi])) bi = (int)i; return bi; };
  int iy2 = pick("Y2_"), iy3 = pick("Y3_"), iz2 = pick("Z2_"), iy4 = pick("Y4_");
  std::printf("best: %s %s %s %s\n", vs[iy2].nm.c_str(), vs[iy3].nm.c_str(), vs[iz2].nm.c_str(), vs[iy4].nm.c_str());
  struct PV { int vi; KF fb; const char *bn; int bl; };
  std::vector<PV> pv = {{0, kern_s<2>, "S2", 2}, {3, kern_s<2>, "S2", 2}, {iy2, kern_s<2>, "S2", 2}, {iy2, kern_s<1>, "S1", 1},
                        {iy3, kern_s<2>, "S2", 2}, {iy3, kern_s<1>, "S1", 1}, {iz2, kern_s<2>, "S2", 2}, {iz2, kern_s<1>, "S1", 1},
                        {2, kern_s<2>, "S2", 2}, {iy4, kern_s<1>, "S1", 1}};
  std::printf("pairs (vector thread | scalar sibling): vec avg max | sca avg max | lanes/ns per core\n");
  for (int rep = 0; rep < 2; ++rep) {
    for (auto &p : pv) {
      Res r = run(vs[p.vi].f, p.fb, ev, od, IT);
      std::printf("%-9s|%s L%2d %.3f %.3f | %.3f %.3f  %.2f\n", vs[p.vi].nm.c_str(), p.bn, vs[p.vi].lanes + p.bl, r.a_avg, r.a_max, r.b_avg, r.b_max,
                  vs[p.vi].lanes / r.a_avg + p.bl / r.b_avg);
      std::fflush(stdout);
    }
    std::printf("--\n");
  }
  std::printf("sink %llu\n", (unsigned long long)sink.load());
}
