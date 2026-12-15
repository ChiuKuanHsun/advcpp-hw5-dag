// probe: S scalar chains doing K rounds per iteration + V ymm (vpmullq) vectors doing 1 round. Ignores stdin.
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <thread>
#include <vector>
#include <atomic>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
static inline std::uint64_t mix(std::uint64_t x){x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
__attribute__((target("avx512f,avx512dq,avx512vl"))) static inline __m256i vmixq(__m256i x){
  x=_mm256_xor_si256(x,_mm256_srli_epi64(x,30)); x=_mm256_mullo_epi64(x,_mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL));
  x=_mm256_xor_si256(x,_mm256_srli_epi64(x,27)); x=_mm256_mullo_epi64(x,_mm256_set1_epi64x(0x94D049BB133111EBULL));
  return _mm256_xor_si256(x,_mm256_srli_epi64(x,31)); }
static inline __attribute__((always_inline)) std::uint64_t mixb(std::uint64_t x, std::uint64_t c30, std::uint64_t c27, std::uint64_t c31, std::uint64_t m1, std::uint64_t m2){
  std::uint64_t t;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c30)); x ^= t; x *= m1;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c27)); x ^= t; x *= m2;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c31)); return x ^ t; }
__attribute__((target("avx512f,avx512dq"))) static inline __m512i vmixz(__m512i x){
  x=_mm512_xor_si512(x,_mm512_srli_epi64(x,30)); x=_mm512_mullo_epi64(x,_mm512_set1_epi64(0xBF58476D1CE4E5B9ULL));
  x=_mm512_xor_si512(x,_mm512_srli_epi64(x,27)); x=_mm512_mullo_epi64(x,_mm512_set1_epi64(0x94D049BB133111EBULL));
  return _mm512_xor_si512(x,_mm512_srli_epi64(x,31)); }
// probe up18: latency-worker (1 scalar chain on CPU 0) step vs background load
// probe up58 (was up55): step time of zmm/ymm/scalar mixes, 6 threads (1 per core) and 12 threads, latency-bound region
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
std::atomic<std::uint64_t> sink;
template<int S,int Y,int Z> __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"),noinline)) std::uint64_t kern(std::uint32_t steps, std::uint64_t seed){
  __m512i z[Z>0?Z:1],zb[Z>0?Z:1]; __m256i y[Y>0?Y:1],yb[Y>0?Y:1]; std::uint64_t xs[S>0?S:1],bs[S>0?S:1];
  const __m512i one8=_mm512_set1_epi64(1); const __m256i one4=_mm256_set1_epi64x(1);
  std::uint64_t c30=30,c27=27,c31=31,m1=0xBF58476D1CE4E5B9ULL,m2=0x94D049BB133111EBULL;
  asm volatile("" : "+r"(c30),"+r"(c27),"+r"(c31),"+r"(m1),"+r"(m2));
  for(int i=0;i<Z;i++){z[i]=_mm512_set1_epi64(seed+i);zb[i]=_mm512_set1_epi64(GOLDEN+i);}
  for(int i=0;i<Y;i++){y[i]=_mm256_set1_epi64x(seed+7*i);yb[i]=_mm256_set1_epi64x(GOLDEN+3*i);}
  for(int i=0;i<S;i++){xs[i]=seed*3+i;bs[i]=GOLDEN+i;}
  for(std::uint32_t r=0;r<steps;r+=2){
#pragma GCC unroll 2
    for(int u=0;u<2;u++){
#pragma GCC unroll 8
      for(int i=0;i<Z;i++){z[i]=vmixz(_mm512_add_epi64(z[i],zb[i]));zb[i]=_mm512_add_epi64(zb[i],one8);}
#pragma GCC unroll 8
      for(int i=0;i<Y;i++){y[i]=vmixq(_mm256_add_epi64(y[i],yb[i]));yb[i]=_mm256_add_epi64(yb[i],one4);}
#pragma GCC unroll 8
      for(int i=0;i<S;i++)xs[i]=mixb(xs[i]+bs[i]+r+u,c30,c27,c31,m1,m2);
    }
  }
  std::uint64_t o=0; alignas(64) std::uint64_t t[8];
  for(int i=0;i<Z;i++){_mm512_store_si512((__m512i*)t,z[i]);for(int k=0;k<8;k++)o^=t[k];}
  for(int i=0;i<Y;i++){_mm256_store_si256((__m256i*)t,y[i]);for(int k=0;k<4;k++)o^=t[k];}
  for(int i=0;i<S;i++)o^=xs[i]; return o;
}
static void pin(int c){ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); }

struct Lane { std::uint32_t v, cost, round; std::uint64_t x; };
__attribute__((target("avx512f,avx512dq"))) static inline __m512i vmix8(__m512i x) {
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 30));
    x = _mm512_mullo_epi64(x, _mm512_set1_epi64(0xBF58476D1CE4E5B9ULL));
    x = _mm512_xor_si512(x, _mm512_srli_epi64(x, 27));
    x = _mm512_mullo_epi64(x, _mm512_set1_epi64(0x94D049BB133111EBULL));
    return _mm512_xor_si512(x, _mm512_srli_epi64(x, 31));
}
__attribute__((target("avx512f,avx512dq"), noinline)) static void run_m8(Lane *VL, std::uint32_t steps) {
    __m512i vx, vb; alignas(64) std::uint64_t tx[8], tb[8];
    for (int k = 0; k < 8; ++k) { tx[k] = VL[k].x; tb[k] = GOLDEN + VL[k].round; }
    vx = _mm512_load_si512(tx); vb = _mm512_load_si512(tb);
    const __m512i one = _mm512_set1_epi64(1);
    for (std::uint32_t r = 0; r < steps; ++r) { vx = vmix8(_mm512_add_epi64(vx, vb)); vb = _mm512_add_epi64(vb, one); }
    _mm512_store_si512(tx, vx);
    for (int k = 0; k < 8; ++k) { VL[k].x = tx[k]; VL[k].round += steps; }
}
static std::atomic<int> stop_spin{0};
// mode: 0 kern Z1, 1 kern S1Y2, 2 run_m8 calls of cs steps, 3 kern Y2
template<int S,int Y,int Z> static double kt(std::uint32_t steps, int k){ return (double)(sink^=kern<S,Y,Z>(steps,k+1)); }
static double run(int T, int mode, double secs, std::uint32_t cs, int spin_sib, int split){
  std::uint32_t steps=(std::uint32_t)(secs/2.6e-9); steps&=~1u;
  std::vector<std::thread> th; std::vector<std::thread> sp; std::vector<double> per(T,0);
  stop_spin=0;
  if(spin_sib) for(int k=0;k<T;k++) sp.emplace_back([k]{ pin(2*k+1); while(!stop_spin.load(std::memory_order_relaxed)) _mm_pause(); });
  double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{ pin(2*k); double t0=now(); int m = split && k>=T/2 ? 1 : mode;
    if(m==0) kt<0,0,1>(steps,k); else if(m==1) kt<1,2,0>(steps,k); else if(m==3) kt<0,2,0>(steps,k);
    else { Lane L[8]; for(int i=0;i<8;i++) L[i]={0,0,0,(std::uint64_t)(k*8+i)}; for(std::uint32_t d=0; d<steps; d+=cs) run_m8(L, cs); sink^=L[3].x; }
    per[k]=(now()-t0)*1e9/steps; });
  for(auto&x:th)x.join(); double e=now(); stop_spin=1; for(auto&x:sp)x.join();
  if(split){ double z=0,y=0; for(int k=0;k<T;k++) (k>=T/2? y:z)+=per[k]; printf("   split: Z1 %.3f S1Y2 %.3f\n", z/(T/2), y/(T-T/2)); }
  return (e-a)*1e9/steps;
}
int main(){
  run(6,0,0.3,0,0,0);
  for(int rep=0;rep<2;rep++){
    printf("A Z1 0.25s      %.3f\n", run(6,0,0.25,0,0,0)); fflush(stdout);
    printf("B Z1 2s         %.3f\n", run(6,0,2.0,0,0,0)); fflush(stdout);
    printf("C S1Y2 2s       %.3f\n", run(6,1,2.0,0,0,0)); fflush(stdout);
    printf("C2 Y2 2s        %.3f\n", run(6,3,2.0,0,0,0)); fflush(stdout);
    printf("D m8 cs4000 1s  %.3f\n", run(6,2,1.0,4000,0,0)); fflush(stdout);
    printf("E m8 cs63000 1s %.3f\n", run(6,2,1.0,63000,0,0)); fflush(stdout);
    printf("F Z1 sib-spin   %.3f\n", run(6,0,0.5,0,1,0)); fflush(stdout);
    printf("F2 S1Y2 sib-spin %.3f\n", run(6,1,0.5,0,1,0)); fflush(stdout);
    printf("G Z1|S1Y2 split %.3f\n", run(6,0,0.5,0,0,1)); fflush(stdout);
    printf("H Z1 T1         %.3f\n", run(1,0,0.5,0,0,0)); fflush(stdout);
  }
}
