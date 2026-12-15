// probe up16: page-fault cost, THP availability, parallel faulting. Ignores stdin.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
static double now(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec*1e-6;}
static void cat(const char*p){ FILE*f=fopen(p,"r"); char b[256]="(null)"; if(f){ if(!fgets(b,sizeof b,f)) strcpy(b,"(empty)"); fclose(f);} b[strcspn(b,"\n")]=0; printf("%s: %s\n",p,b); }
static long anon_huge(){ FILE*f=fopen("/proc/self/smaps_rollup","r"); if(!f) return -1; char l[256]; long v=-1; while(fgets(l,sizeof l,f)) if(!strncmp(l,"AnonHugePages:",14)) v=atol(l+14); fclose(f); return v; }
const size_t SZ=20u<<20;
static char* region(bool huge){
  size_t al=2u<<20; char*m=(char*)mmap(nullptr,SZ+al,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  char*a=(char*)(((uintptr_t)m+al-1)&~(uintptr_t)(al-1));
  if(huge) printf("  madvise=%d ", madvise(a,SZ,MADV_HUGEPAGE));
  return a;
}
static void touch_par(char*a,size_t sz,int T){ std::vector<std::thread> t; for(int i=0;i<T;i++) t.emplace_back([=]{ size_t lo=sz*i/T, hi=sz*(i+1)/T; for(size_t k=lo;k<hi;k+=4096) a[k]=1;}); for(auto&x:t)x.join(); }
int main(){
  cat("/sys/kernel/mm/transparent_hugepage/enabled"); cat("/sys/kernel/mm/transparent_hugepage/defrag");
  cat("/proc/sys/vm/overcommit_memory");
  printf("AnonHuge start %ld kB\n", anon_huge());
  for(int r=0;r<3;r++){
    char*a=region(false); double t0=now(); for(size_t k=0;k<SZ;k+=4096) a[k]=1; double t1=now();
    printf("4K touch-1byte/page 20MB %.3f ms\n", t1-t0);
    char*b=region(false); t0=now(); memset(b,1,SZ); t1=now(); printf("4K memset 20MB %.3f ms\n", t1-t0);
    char*c=region(true); long h0=anon_huge(); t0=now(); for(size_t k=0;k<SZ;k+=4096) c[k]=1; t1=now(); printf("THP touch 20MB %.3f ms  anonhuge +%ld kB\n", t1-t0, anon_huge()-h0);
    char*d=region(true); t0=now(); memset(d,1,SZ); t1=now(); printf("  THP memset 20MB %.3f ms\n", t1-t0);
    char*e=region(false); t0=now(); touch_par(e,SZ,12); t1=now(); printf("4K par12 touch 20MB %.3f ms\n", t1-t0);
    char*f=region(false); t0=now(); touch_par(f,SZ,6); t1=now(); printf("4K par6 touch 20MB %.3f ms\n", t1-t0);
    char*g=region(true); t0=now(); touch_par(g,SZ,12); t1=now(); printf("  THP par12 touch 20MB %.3f ms\n", t1-t0);
    t0=now(); char*h=(char*)mmap(nullptr,SZ,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_POPULATE,-1,0); t1=now(); printf("4K MAP_POPULATE 20MB %.3f ms\n", t1-t0);
    t0=now(); munmap(h,SZ); t1=now(); printf("munmap 20MB %.3f ms\n", t1-t0);
    t0=now(); munmap(c,SZ); t1=now(); printf("munmap THP 20MB %.3f ms\n", t1-t0);
  }
  // State-like: vector zero-init of 2.4MB, 4K vs THP
  for(int r=0;r<2;r++){
    double t0=now(); std::vector<uint64_t> h(200000); std::vector<uint32_t> l(200000); double t1=now(); printf("State vectors %.3f ms\n", t1-t0);
  }
}
