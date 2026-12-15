#include <cstdint>
#include <cstdio>
#include <chrono>
#include <thread>
#include <vector>
#include <atomic>
#pragma GCC push_options
#pragma GCC target("avx2")
#include <immintrin.h>
constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
static inline std::uint64_t mix(std::uint64_t x){x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
__attribute__((target("avx2"))) static inline __m256i mul64c(__m256i x, __m256i blo, __m256i bhi){
  __m256i p0=_mm256_mul_epu32(x,blo);
  __m256i p1=_mm256_mul_epu32(x,bhi);
  __m256i p2=_mm256_mul_epu32(_mm256_srli_epi64(x,32),blo);
  return _mm256_add_epi64(p0,_mm256_slli_epi64(_mm256_add_epi64(p1,p2),32));
}
__attribute__((target("avx2"))) static inline __m256i vmix(__m256i x){
  const __m256i c1lo=_mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL&0xffffffff), c1hi=_mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL>>32);
  const __m256i c2lo=_mm256_set1_epi64x(0x94D049BB133111EBULL&0xffffffff), c2hi=_mm256_set1_epi64x(0x94D049BB133111EBULL>>32);
  x=_mm256_xor_si256(x,_mm256_srli_epi64(x,30)); x=mul64c(x,c1lo,c1hi);
  x=_mm256_xor_si256(x,_mm256_srli_epi64(x,27)); x=mul64c(x,c2lo,c2hi);
  return _mm256_xor_si256(x,_mm256_srli_epi64(x,31));
}
// V vectors (4 lanes each) + S scalar lanes interleaved
template<int V,int S> __attribute__((target("avx2"),noinline)) std::uint64_t run(std::uint32_t steps, std::uint64_t seed){
  __m256i x[V>0?V:1], b[V>0?V:1]; std::uint64_t xs[S>0?S:1], bs[S>0?S:1];
  for(int i=0;i<V;i++){x[i]=_mm256_set_epi64x(seed+i*4,seed+i*4+1,seed+i*4+2,seed+i*4+3); b[i]=_mm256_set_epi64x(GOLDEN+1,GOLDEN+2,GOLDEN+3,GOLDEN+i);}
  for(int i=0;i<S;i++){xs[i]=seed*7+i;bs[i]=GOLDEN+i;}
  __m256i one=_mm256_set1_epi64x(1);
  for(std::uint32_t r=0;r<steps;r++){
#pragma GCC unroll 8
    for(int i=0;i<V;i++){ x[i]=vmix(_mm256_add_epi64(x[i],b[i])); b[i]=_mm256_add_epi64(b[i],one);}
#pragma GCC unroll 8
    for(int i=0;i<S;i++) xs[i]=mix(xs[i]+bs[i]+r);
  }
  std::uint64_t o=0; alignas(32) std::uint64_t t[4];
  for(int i=0;i<V;i++){_mm256_store_si256((__m256i*)t,x[i]);o^=t[0]^t[1]^t[2]^t[3];}
  for(int i=0;i<S;i++)o^=xs[i]; return o;
}
__attribute__((target("avx2"),noinline)) bool check(){ alignas(32) std::uint64_t in[4]={1,2,0xdeadbeefcafebabeULL,~0ULL},out[4]; _mm256_store_si256((__m256i*)out,vmix(_mm256_load_si256((__m256i*)in)));
    for(int i=0;i<4;i++) if(out[i]!=mix(in[i])) return false; return true; }
#pragma GCC pop_options
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
std::atomic<std::uint64_t> sink;
template<int V,int S> void t(int T){
  std::uint32_t steps=200000000/(4*V+S)*(T==1?1:1); std::vector<std::thread> th; double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{sink^=run<V,S>(steps,k+1);});
  for(auto&x:th)x.join(); double b=now(); double lanes=4*V+S;
  printf("T=%2d V=%d S=%d lanes=%2.0f: %.3f ns/step  %.4f ns/lane-round/thread  agg %.4f ns/round\n",T,V,S,lanes,(b-a)*1e9/steps,(b-a)*1e9/steps/lanes,(b-a)*1e9/steps/lanes/T);
}
int main(){
  // correctness check of vmix vs mix
  if(!check()){puts("MISMATCH");return 1;} puts("vmix ok");
  int Ts[]={6,12};
  for(int T:Ts){ t<0,4>(T); t<2,0>(T); t<4,0>(T); t<6,0>(T); t<8,0>(T); t<2,4>(T); t<3,3>(T); t<4,4>(T); t<6,4>(T); t<6,2>(T);}
  t<4,0>(1); t<0,4>(1);
}
