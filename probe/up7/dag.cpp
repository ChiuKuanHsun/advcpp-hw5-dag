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
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
std::atomic<std::uint64_t> sink;
template<int S,int V,int K> double benchc(const std::vector<int>&cpus, double *agg){
  const double vl=4.0*V, sl=(double)S*K; std::uint32_t steps=(std::uint32_t)(2.0e8/(vl+sl));
  std::vector<std::thread> th; double a=now();
  for(int c: cpus) th.emplace_back([&,c]{ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); sink^=run<S,V,K>(steps,c+1); });
  for(auto&x:th)x.join(); double b=now(); if(agg) *agg=(b-a)*1e9/steps/(vl+sl)/cpus.size(); return (b-a)*1e9/steps; }
int main(){
  double ag;
  // sibling detection: two scalar chains on cpu pairs
  for (int c=1;c<12;c++){ double st=benchc<0,4,1>({0,c},&ag); printf("pair 0,%d V4 step %.3f%c",c,st,10); }
  std::vector<int> even={0,2,4,6,8,10}, low={0,1,2,3,4,5};
  struct R{const char*n; double (*f)(const std::vector<int>&,double*);};
  R rs[]={{"S2V4",benchc<2,4,1>},{"S2V5",benchc<2,5,1>},{"S2V6",benchc<2,6,1>},{"S3V6",benchc<3,6,1>},{"S0V4",benchc<0,4,1>},{"S1V3",benchc<1,3,1>},{"S2V2",benchc<2,2,1>},{"S1V2",benchc<1,2,1>},{"S2V3",benchc<2,3,1>},{"S1V1",benchc<1,1,1>}};
  for(auto set: {even, low}) for(auto&r: rs){ double st=r.f(set,&ag); printf("6thr %s %s step %.3f agg %.4f%c", set[1]==2?"even":"low ", r.n, st, ag, 10); }
  std::vector<int> all={0,1,2,3,4,5,6,7,8,9,10,11};
  R r12[]={{"S1V2",benchc<1,2,1>},{"S2V2",benchc<2,2,1>},{"S1V1",benchc<1,1,1>},{"S2V1",benchc<2,1,1>},{"S2V0",benchc<2,0,1>},{"S1V0",benchc<1,0,1>}};
  for(auto&r: r12){ double st=r.f(all,&ag); printf("12thr %s step %.3f agg %.4f%c", r.n, st, ag, 10); }
}
