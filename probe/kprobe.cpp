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
template<int S,int V,int K> void bench(int T){
  const double vl=4.0*V, sl=(double)S*K; std::uint32_t steps=(std::uint32_t)(3.0e8/(vl+sl));
  std::vector<std::thread> th; double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{ cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(k%12,&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); sink^=run<S,V,K>(steps,k+1); });
  for(auto&x:th)x.join(); double b=now(); double it=(b-a)*1e9/steps;
  printf("T=%2d S=%d V=%d K=%d iter %.3f ns  scalar-step %.3f  vec-step %.3f  agg %.4f ns/round\n",T,S,V,K,it,S?it/K:0.0,V?it:0.0,(b-a)*1e9/steps/(vl+sl)/T); }
int main(){
  for(int T: {12,6}){
    bench<2,4,1>(T); bench<2,4,2>(T); bench<2,4,3>(T); bench<1,4,2>(T); bench<1,4,3>(T); bench<2,3,2>(T); bench<1,3,2>(T); bench<2,2,2>(T); bench<1,2,2>(T); bench<2,0,1>(T); bench<1,0,1>(T);
  }
}
