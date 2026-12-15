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
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
std::atomic<std::uint64_t> sink;
std::atomic<bool> stop_flag;
// background kernel: S scalar (shrx) + Y ymm + Z zmm chains, CH rounds per chunk; returns lane-rounds done
template<int S,int Y,int Z> __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"),noinline)) std::uint64_t bgk(std::uint64_t seed){
  __m512i z[Z>0?Z:1],zb[Z>0?Z:1]; __m256i y[Y>0?Y:1],yb[Y>0?Y:1]; std::uint64_t xs[S>0?S:1],bs[S>0?S:1];
  const __m512i one8=_mm512_set1_epi64(1); const __m256i one4=_mm256_set1_epi64x(1);
  std::uint64_t c30=30,c27=27,c31=31,m1=0xBF58476D1CE4E5B9ULL,m2=0x94D049BB133111EBULL;
  asm volatile("" : "+r"(c30),"+r"(c27),"+r"(c31),"+r"(m1),"+r"(m2));
  for(int i=0;i<Z;i++){z[i]=_mm512_set1_epi64(seed+i);zb[i]=_mm512_set1_epi64(GOLDEN+i);}
  for(int i=0;i<Y;i++){y[i]=_mm256_set1_epi64x(seed+7*i);yb[i]=_mm256_set1_epi64x(GOLDEN+3*i);}
  for(int i=0;i<S;i++){xs[i]=seed*3+i;bs[i]=GOLDEN+i;}
  std::uint64_t chunks=0;
  while(!stop_flag.load(std::memory_order_relaxed)){
    for(std::uint32_t r=0;r<4096;r+=2){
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
    ++chunks;
  }
  std::uint64_t o=0; alignas(64) std::uint64_t t[8];
  for(int i=0;i<Z;i++){_mm512_store_si512((__m512i*)t,z[i]);for(int k=0;k<8;k++)o^=t[k];}
  for(int i=0;i<Y;i++){_mm256_store_si256((__m256i*)t,y[i]);for(int k=0;k<4;k++)o^=t[k];}
  for(int i=0;i<S;i++)o^=xs[i]; sink^=o;
  return chunks*4096ull*(8*Z+4*Y+S);
}
__attribute__((target("bmi2"),noinline)) std::uint64_t lwk(std::uint64_t seed){
  std::uint64_t c30=30,c27=27,c31=31,m1=0xBF58476D1CE4E5B9ULL,m2=0x94D049BB133111EBULL;
  asm volatile("" : "+r"(c30),"+r"(c27),"+r"(c31),"+r"(m1),"+r"(m2));
  std::uint64_t x=seed, rounds=0;
  while(!stop_flag.load(std::memory_order_relaxed)){
    for(std::uint32_t r=0;r<4096;r++) x=mixb(x+GOLDEN+r,c30,c27,c31,m1,m2);
    rounds+=4096;
  }
  sink^=x; return rounds;
}
static void pin(int c){ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); }
typedef std::uint64_t (*BgFn)(std::uint64_t);
static void scen(const char*nm, BgFn fn, std::vector<int> cpus, bool lw=true){
  stop_flag=false; std::atomic<std::uint64_t> bgr{0}; std::uint64_t lwr=0;
  std::vector<std::thread> th; double a=now();
  for(int c:cpus) th.emplace_back([&,c]{ pin(c); bgr+=fn(c+1); });
  std::thread l; if(lw) l=std::thread([&]{ pin(0); lwr=lwk(12345); });
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  stop_flag=true; for(auto&x:th)x.join(); if(lw) l.join(); double b=now();
  double el=(b-a)*1e9;
  printf("%-26s bg=%2zu LW step %.3f ns | bg agg %.4f ns/round (machine) %s\n", nm, cpus.size(), lwr? el/lwr:0.0, bgr? el/bgr:0.0, "");
  fflush(stdout);
}
static std::vector<int> rng_(int a,int b,int st=1){ std::vector<int> v; for(int i=a;i<=b;i+=st) v.push_back(i); return v; }
int main(){
  for(int rep=0;rep<2;rep++){
    scen("LW alone", bgk<2,6,0>, {});
    scen("S2Y6 on 1..11", bgk<2,6,0>, rng_(1,11));
    scen("S2Y6 on 2..11", bgk<2,6,0>, rng_(2,11));
    scen("S2Y4 on 2..11", bgk<2,4,0>, rng_(2,11));
    scen("S2Y2 on 2..11", bgk<2,2,0>, rng_(2,11));
    scen("S4 scalar on 1..11", bgk<4,0,0>, rng_(1,11));
    scen("S4 scalar on 2..11", bgk<4,0,0>, rng_(2,11));
    scen("S3 scalar on 2..11", bgk<3,0,0>, rng_(2,11));
    scen("S2Y6 on 2,4..10 (5 cores)", bgk<2,6,0>, rng_(2,10,2));
    scen("S2Y6 on 2..7 (3 cores)", bgk<2,6,0>, rng_(2,7));
    scen("S2Y6 on 2..5 (2 cores)", bgk<2,6,0>, rng_(2,5));
    scen("S4 scalar on 2,4..10", bgk<4,0,0>, rng_(2,10,2));
    scen("S2Z3 on 2..11", bgk<2,0,3>, rng_(2,11));
    scen("S2Y6 12thr no LW", bgk<2,6,0>, rng_(0,11), false);
    scen("S4 scalar 12thr no LW", bgk<4,0,0>, rng_(0,11), false);
  }
}
