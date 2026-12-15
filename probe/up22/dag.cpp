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
// probe up20: step time of small lane mixes (latency-bound region), 6 threads (1/core) and 12 threads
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
template<int S,int Y,int Z> void b(int T){
  const int lanes=S+4*Y+8*Z; std::uint32_t steps=40000000u/ (lanes<8?8:lanes) * 2; steps&=~1u;
  std::vector<std::thread> th; double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{ pin(T==6? 2*k : k); sink^=kern<S,Y,Z>(steps,k+1); });
  for(auto&x:th)x.join(); double e=now();
  double step=(e-a)*1e9/steps;
  printf("T=%2d S%dY%dZ%d lanes/thr %2d lanes/core %2d  step %.3f ns\n",T,S,Y,Z,lanes,lanes*(T==6?1:2),step); fflush(stdout);
}
int main(){
  // 6 threads (one per core): fuller matrix around 5..18 lanes per core
  b<1,1,0>(6); b<0,2,0>(6); b<1,2,0>(6); b<2,2,0>(6); b<3,2,0>(6);
  b<0,3,0>(6); b<1,3,0>(6); b<2,3,0>(6); b<3,3,0>(6); b<4,3,0>(6);
  b<0,4,0>(6); b<1,4,0>(6); b<2,4,0>(6); b<3,4,0>(6);
  b<0,5,0>(6); b<1,5,0>(6); b<2,5,0>(6);
  b<1,0,1>(6); b<2,0,1>(6); b<3,0,1>(6); b<1,1,1>(6); b<1,2,1>(6); b<0,2,1>(6); b<1,0,2>(6); b<0,3,1>(6);
  // 12 threads: 4..9 lanes per thread
  b<0,1,0>(12); b<1,1,0>(12); b<0,2,0>(12); b<1,2,0>(12); b<0,1,1>(12); b<1,0,1>(12); b<0,0,1>(12);
  // repeat key ones
  b<1,3,0>(6); b<0,4,0>(6); b<1,4,0>(6); b<2,4,0>(6); b<1,2,0>(6);
}
