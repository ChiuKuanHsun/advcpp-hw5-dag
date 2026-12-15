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
template<int S,int V,int K> __attribute__((target("avx512f,avx512dq,avx512vl"),noinline)) std::uint64_t run(std::uint32_t steps,std::uint64_t seed){
  __m256i x[V>0?V:1],b[V>0?V:1]; std::uint64_t xs[S>0?S:1],bs[S>0?S:1]; const __m256i one=_mm256_set1_epi64x(1);
  for(int i=0;i<V;i++){x[i]=_mm256_set1_epi64x(seed+i);b[i]=_mm256_set_epi64x(GOLDEN,GOLDEN+1,GOLDEN+2,GOLDEN+i);}
  for(int i=0;i<S;i++){xs[i]=seed*3+i;bs[i]=GOLDEN+i;}
  for(std::uint32_t r=0;r<steps;r++){
#pragma GCC unroll 8
    for(int i=0;i<V;i++){x[i]=vmixq(_mm256_add_epi64(x[i],b[i]));b[i]=_mm256_add_epi64(b[i],one);}
#pragma GCC unroll 4
    for(int k=0;k<K;k++){
#pragma GCC unroll 4
      for(int i=0;i<S;i++)xs[i]=mix(xs[i]+bs[i]+(r*K+k));
    }
  }
  alignas(32) std::uint64_t t[4]; std::uint64_t o=0; for(int i=0;i<V;i++){_mm256_store_si256((__m256i*)t,x[i]);for(int k=0;k<4;k++)o^=t[k];} for(int i=0;i<S;i++)o^=xs[i]; return o; }
static inline __attribute__((always_inline)) std::uint64_t mixb(std::uint64_t x, std::uint64_t c30, std::uint64_t c27, std::uint64_t c31, std::uint64_t m1, std::uint64_t m2){
  std::uint64_t t;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c30)); x ^= t; x *= m1;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c27)); x ^= t; x *= m2;
  asm("shrx %2, %1, %0" : "=r"(t) : "r"(x), "r"(c31)); return x ^ t; }
template<int S,int V> __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"),noinline)) std::uint64_t runb(std::uint32_t steps,std::uint64_t seed){
  __m256i x[V>0?V:1],b[V>0?V:1]; std::uint64_t xs[S>0?S:1],bs[S>0?S:1]; const __m256i one=_mm256_set1_epi64x(1);
  std::uint64_t c30=30,c27=27,c31=31,m1=0xBF58476D1CE4E5B9ULL,m2=0x94D049BB133111EBULL;
  asm volatile("" : "+r"(c30),"+r"(c27),"+r"(c31),"+r"(m1),"+r"(m2));
  for(int i=0;i<V;i++){x[i]=_mm256_set1_epi64x(seed+i);b[i]=_mm256_set_epi64x(GOLDEN,GOLDEN+1,GOLDEN+2,GOLDEN+i);}
  for(int i=0;i<S;i++){xs[i]=seed*3+i;bs[i]=GOLDEN+i;}
  for(std::uint32_t r=0;r<steps;r++){
#pragma GCC unroll 8
    for(int i=0;i<V;i++){x[i]=vmixq(_mm256_add_epi64(x[i],b[i]));b[i]=_mm256_add_epi64(b[i],one);}
#pragma GCC unroll 4
    for(int i=0;i<S;i++)xs[i]=mixb(xs[i]+bs[i]+r,c30,c27,c31,m1,m2);
  }
  alignas(32) std::uint64_t t[4]; std::uint64_t o=0; for(int i=0;i<V;i++){_mm256_store_si256((__m256i*)t,x[i]);for(int k=0;k<4;k++)o^=t[k];} for(int i=0;i<S;i++)o^=xs[i]; return o; }
template<int S,int V,int U> __attribute__((target("avx512f,avx512dq,avx512vl,bmi2"),noinline)) std::uint64_t runc(std::uint32_t steps,std::uint64_t seed){
  __m256i x[V>0?V:1],b[V>0?V:1]; std::uint64_t xs[S>0?S:1],bs[S>0?S:1]; const __m256i one=_mm256_set1_epi64x(1);
  std::uint64_t c30=30,c27=27,c31=31,m1=0xBF58476D1CE4E5B9ULL,m2=0x94D049BB133111EBULL;
  asm volatile("" : "+r"(c30),"+r"(c27),"+r"(c31),"+r"(m1),"+r"(m2));
  for(int i=0;i<V;i++){x[i]=_mm256_set1_epi64x(seed+i);b[i]=_mm256_set_epi64x(GOLDEN,GOLDEN+1,GOLDEN+2,GOLDEN+i);}
  for(int i=0;i<S;i++){xs[i]=seed*3+i;bs[i]=GOLDEN+i;}
  for(std::uint32_t r0=0;r0<steps;r0+=U){
#pragma GCC unroll 4
   for(int u=0;u<U;u++){ std::uint32_t r=r0+u;
#pragma GCC unroll 8
    for(int i=0;i<V;i++){x[i]=vmixq(_mm256_add_epi64(x[i],b[i]));b[i]=_mm256_add_epi64(b[i],one);}
#pragma GCC unroll 4
    for(int i=0;i<S;i++)xs[i]=mixb(xs[i]+bs[i]+r,c30,c27,c31,m1,m2);
   }
  }
  alignas(32) std::uint64_t t[4]; std::uint64_t o=0; for(int i=0;i<V;i++){_mm256_store_si256((__m256i*)t,x[i]);for(int k=0;k<4;k++)o^=t[k];} for(int i=0;i<S;i++)o^=xs[i]; return o; }
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
std::atomic<std::uint64_t> sink;
template<int S,int V,int K> void bench(int T){
  const double vl=4.0*V, sl=(double)S*K; std::uint32_t steps=(std::uint32_t)(3.0e8/(vl+sl));
  std::vector<std::thread> th; double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k%12,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); sink^=run<S,V,K>(steps,k+1); });
  for(auto&x:th)x.join(); double b=now(); double it=(b-a)*1e9/steps;
  printf("T=%2d S=%d V=%d K=%d iter %.3f ns  scalar-step %.3f  vec-step %.3f  agg %.4f ns/round\n",T,S,V,K,it,S?it/K:0.0,V?it:0.0,(b-a)*1e9/steps/(vl+sl)/T); }
template<int S,int V,bool B> void benchb(int T){
  const double vl=4.0*V, sl=(double)S; std::uint32_t steps=(std::uint32_t)(3.0e8/(vl+sl));
  std::vector<std::thread> th; double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k%12,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); sink^= B? runb<S,V>(steps,k+1) : run<S,V,1>(steps,k+1); });
  for(auto&x:th)x.join(); double b=now();
  printf("T=%2d S=%d V=%d %s step %.3f agg %.4f%c",T,S,V,B?"shrx":"orig",(b-a)*1e9/steps,(b-a)*1e9/steps/(vl+sl)/T,10); }
#include <atomic>
static std::atomic<bool> stopf;
typedef std::uint64_t (*KF)(std::uint32_t, std::uint64_t);
static void pin(int c){ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); }
// LW chain kernel lw on cpu0, sibling kernel sib on cpu1 (lanes sl), others S2V6U2 on cpus 2..11
static void lwtest(const char *name, KF lw, KF sib, double sl){
  stopf=false; std::vector<std::thread> th; double lwstep=0, sibagg=0;
  const std::uint32_t N=250000000; // ~1 s at 2.5 ns
  for(int c=1;c<12;c++) th.emplace_back([&,c]{ pin(c); double a=now(); std::uint64_t rounds=0; KF f = (c==1)? sib : runc<2,6,2>; double lanes = (c==1)? sl : 26;
     if(c==1 && !sib){ while(!stopf.load()) {} return; }
     while(!stopf.load(std::memory_order_relaxed)){ sink^=f(200000,c); rounds+=200000; }
     double b=now(); if(c==1) sibagg=(b-a)*1e9/rounds/lanes; });
  pin(0); double a=now(); sink^=lw(N,7); double b=now(); lwstep=(b-a)*1e9/N; stopf=true;
  for(auto&x:th)x.join();
  printf("%-28s LW step %.3f  sibling ns/lane-round %.4f%c", name, lwstep, sibagg, 10); }
template<int S,int V,int U> void benchc(int T){
  const double vl=4.0*V, sl=(double)S; std::uint32_t steps=(std::uint32_t)(3.0e8/(vl+sl)); steps&=~7u;
  std::vector<std::thread> th; double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k%12,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); sink^= runc<S,V,U>(steps,k+1); });
  for(auto&x:th)x.join(); double b=now();
  printf("T=%2d S=%d V=%d U=%d step %.3f agg %.4f%c",T,S,V,U,(b-a)*1e9/steps,(b-a)*1e9/steps/(vl+sl)/T,10); }
int main(){
  for(int rep=0;rep<2;rep++){
  lwtest("sib S2V6U2", runc<1,0,1>, runc<2,6,2>, 26);
  lwtest("sib S2V4U2", runc<1,0,1>, runc<2,4,2>, 18);
  lwtest("sib S0V6U2", runc<1,0,1>, runc<0,6,2>, 24);
  lwtest("sib S0V4U2", runc<1,0,1>, runc<0,4,2>, 16);
  lwtest("sib S1V6U2", runc<1,0,1>, runc<1,6,2>, 25);
  lwtest("sib idle", runc<1,0,1>, nullptr, 1);
  lwtest("vecLW(S0V1) sib S2V6", runc<0,1,1>, runc<2,6,2>, 26);
  lwtest("vecLW(S0V1) sib S4V0", runc<0,1,1>, runc<4,0,2>, 4);
  }
}
