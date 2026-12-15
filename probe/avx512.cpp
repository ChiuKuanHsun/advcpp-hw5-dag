// AVX-512 availability + throughput probe. Ignores stdin.
#include <cstdint>
#include <cstdio>
#include <csignal>
#include <csetjmp>
#include <chrono>
#include <thread>
#include <vector>
#include <atomic>
#include <immintrin.h>
#include <cpuid.h>
constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
static inline std::uint64_t mix(std::uint64_t x){x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
static sigjmp_buf jb;
static void on_ill(int){ siglongjmp(jb,1); }
__attribute__((target("avx512f,avx512dq"),noinline)) std::uint64_t try512(std::uint64_t a){
  __m512i x=_mm512_set1_epi64(a); x=_mm512_mullo_epi64(x,_mm512_set1_epi64(0xBF58476D1CE4E5B9ULL));
  alignas(64) std::uint64_t t[8]; _mm512_store_si512(t,x); return t[3]; }
__attribute__((target("avx512f,avx512dq,avx512vl"),noinline)) std::uint64_t try256(std::uint64_t a){
  __m256i x=_mm256_set1_epi64x(a); x=_mm256_mullo_epi64(x,_mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL));
  alignas(32) std::uint64_t t[4]; _mm256_store_si256((__m256i*)t,x); return t[1]; }
__attribute__((target("avx512f,avx512dq"))) static inline __m512i vmix512(__m512i x){
  x=_mm512_xor_si512(x,_mm512_srli_epi64(x,30)); x=_mm512_mullo_epi64(x,_mm512_set1_epi64(0xBF58476D1CE4E5B9ULL));
  x=_mm512_xor_si512(x,_mm512_srli_epi64(x,27)); x=_mm512_mullo_epi64(x,_mm512_set1_epi64(0x94D049BB133111EBULL));
  return _mm512_xor_si512(x,_mm512_srli_epi64(x,31)); }
__attribute__((target("avx512f,avx512dq,avx512vl"))) static inline __m256i vmix256(__m256i x){
  x=_mm256_xor_si256(x,_mm256_srli_epi64(x,30)); x=_mm256_mullo_epi64(x,_mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL));
  x=_mm256_xor_si256(x,_mm256_srli_epi64(x,27)); x=_mm256_mullo_epi64(x,_mm256_set1_epi64x(0x94D049BB133111EBULL));
  return _mm256_xor_si256(x,_mm256_srli_epi64(x,31)); }
template<int V,int S> __attribute__((target("avx512f,avx512dq"),noinline)) std::uint64_t run512(std::uint32_t steps,std::uint64_t seed){
  __m512i x[V],b[V]; std::uint64_t xs[S>0?S:1],bs[S>0?S:1]; const __m512i one=_mm512_set1_epi64(1);
  for(int i=0;i<V;i++){x[i]=_mm512_set1_epi64(seed+i);b[i]=_mm512_set_epi64(GOLDEN,GOLDEN+1,GOLDEN+2,GOLDEN+3,GOLDEN+4,GOLDEN+5,GOLDEN+6,GOLDEN+i);}
  for(int i=0;i<S;i++){xs[i]=seed*3+i;bs[i]=GOLDEN+i;}
  for(std::uint32_t r=0;r<steps;r++){
#pragma GCC unroll 8
    for(int i=0;i<V;i++){x[i]=vmix512(_mm512_add_epi64(x[i],b[i]));b[i]=_mm512_add_epi64(b[i],one);}
#pragma GCC unroll 4
    for(int i=0;i<S;i++)xs[i]=mix(xs[i]+bs[i]+r);
  }
  alignas(64) std::uint64_t t[8]; std::uint64_t o=0; for(int i=0;i<V;i++){_mm512_store_si512(t,x[i]);for(int k=0;k<8;k++)o^=t[k];} for(int i=0;i<S;i++)o^=xs[i]; return o; }
template<int V,int S> __attribute__((target("avx512f,avx512dq,avx512vl"),noinline)) std::uint64_t run256(std::uint32_t steps,std::uint64_t seed){
  __m256i x[V],b[V]; std::uint64_t xs[S>0?S:1],bs[S>0?S:1]; const __m256i one=_mm256_set1_epi64x(1);
  for(int i=0;i<V;i++){x[i]=_mm256_set1_epi64x(seed+i);b[i]=_mm256_set_epi64x(GOLDEN,GOLDEN+1,GOLDEN+2,GOLDEN+i);}
  for(int i=0;i<S;i++){xs[i]=seed*3+i;bs[i]=GOLDEN+i;}
  for(std::uint32_t r=0;r<steps;r++){
#pragma GCC unroll 8
    for(int i=0;i<V;i++){x[i]=vmix256(_mm256_add_epi64(x[i],b[i]));b[i]=_mm256_add_epi64(b[i],one);}
#pragma GCC unroll 4
    for(int i=0;i<S;i++)xs[i]=mix(xs[i]+bs[i]+r);
  }
  alignas(32) std::uint64_t t[4]; std::uint64_t o=0; for(int i=0;i<V;i++){_mm256_store_si256((__m256i*)t,x[i]);for(int k=0;k<4;k++)o^=t[k];} for(int i=0;i<S;i++)o^=xs[i]; return o; }
__attribute__((target("avx512f,avx512dq"),noinline)) bool check512(){ alignas(64) std::uint64_t in[8]={1,2,3,0xdeadbeefcafebabeULL,~0ULL,77,1ULL<<63,12345},out[8];
  _mm512_store_si512(out,vmix512(_mm512_load_si512(in))); for(int i=0;i<8;i++) if(out[i]!=mix(in[i])) return false; return true; }
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
std::atomic<std::uint64_t> sink;
template<int W,int V,int S> void bench(int T){ // W=512 or 256
  const double lanes=(W==512?8:4)*V+S; std::uint32_t steps=(std::uint32_t)(4.0e8/lanes);
  std::vector<std::thread> th; double a=now();
  for(int k=0;k<T;k++) th.emplace_back([&,k]{ sink^= (W==512? run512<V,S>(steps,k+1) : run256<V,S>(steps,k+1)); });
  for(auto&x:th)x.join(); double b=now();
  printf("zmm%d T=%2d V=%d S=%d lanes=%3.0f step %.3f ns  agg %.4f ns/round\n",W,T,V,S,lanes,(b-a)*1e9/steps,(b-a)*1e9/steps/lanes/T); }
int main(){
  unsigned a,b,c,d; __cpuid_count(7,0,a,b,c,d);
  printf("cpuid7.ebx avx512f=%u avx512dq=%u avx512vl=%u avx512ifma=%u\n",(b>>16)&1,(b>>17)&1,(b>>31)&1,(b>>21)&1);
  __cpuid(1,a,b,c,d); unsigned osxsave=(c>>27)&1; unsigned long long xcr0=0;
  if(osxsave){ unsigned lo,hi; __asm__ volatile("xgetbv":"=a"(lo),"=d"(hi):"c"(0)); xcr0=((unsigned long long)hi<<32)|lo; }
  printf("osxsave=%u xcr0=0x%llx (zmm state bits 5-7 = %llu)\n",osxsave,xcr0,(xcr0>>5)&7);
  printf("builtin avx512f=%d avx512dq=%d avx512vl=%d\n",__builtin_cpu_supports("avx512f"),__builtin_cpu_supports("avx512dq"),__builtin_cpu_supports("avx512vl"));
  signal(SIGILL,on_ill);
  bool ok512=false, ok256=false;
  if(!sigsetjmp(jb,1)){ std::uint64_t r=try512(5); ok512 = r==5*0xBF58476D1CE4E5B9ULL; }
  if(!sigsetjmp(jb,1)){ std::uint64_t r=try256(5); ok256 = r==5*0xBF58476D1CE4E5B9ULL; }
  printf("exec zmm vpmullq=%d  ymm vpmullq(vl)=%d\n",ok512,ok256);
  if(!ok512 && !ok256) return 0;
  if(ok512) printf("check512=%d\n",check512());
  int Ts[]={1,6,12};
  for(int T:Ts){
    if(ok512){ bench<512,1,0>(T); bench<512,2,0>(T); bench<512,3,0>(T); bench<512,4,0>(T); bench<512,2,2>(T); bench<512,3,2>(T); }
    if(ok256){ bench<256,2,0>(T); bench<256,4,0>(T); bench<256,4,2>(T); }
  }
}
