// probe up15: fixed per-process overheads on the judge. Ignores stdin.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>
#include <atomic>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <unistd.h>
static double now(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec*1e-6;}
static inline std::uint64_t mix(std::uint64_t x){x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
volatile std::uint64_t sink;
static double child_run(int mode, size_t bytes){
  fflush(stdout); double a=now(); pid_t p=fork(); if(p<0) return -1;
  if(p==0){ char*m=(char*)malloc(bytes); memset(m,1,bytes); sink=m[bytes/2];
    if(mode==0){ free(m); exit(0);} else if(mode==1) _exit(0); else { std::vector<std::thread> t; for(int i=0;i<11;i++) t.emplace_back([]{}); for(auto&x:t)x.join(); _exit(0);} }
  int st; waitpid(p,&st,0); return now()-a;
}
int main(){
  double T0=now();
  utsname u; uname(&u); printf("kernel %s %s\n", u.release, u.version);
  for(int r=0;r<3;r++){
    double a=now(); FILE*f=fopen("/proc/cpuinfo","r"); char line[4096]; int k=0; if(f){while(fgets(line,sizeof line,f)) k++; fclose(f);} double b=now();
    FILE*g=fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list","r"); line[0]=0; if(g){ if(!fgets(line,sizeof line,g)) line[0]=0; fclose(g);} double c=now();
    printf("cpuinfo %.3f ms (%d lines)  sysfs %.3f ms [%s]\n", b-a, k, c-b, strtok(line,"\n"));
  }
  for(int r=0;r<3;r++){
    double a=now(); std::vector<std::thread> t; std::atomic<int> x{0}; for(int i=0;i<12;i++) t.emplace_back([&]{x++;}); double b=now(); for(auto&y:t)y.join(); double c=now();
    printf("spawn12 %.3f ms join %.3f ms\n", b-a, c-b);
  }
  for(int r=0;r<3;r++){
    double a=now(); std::vector<std::uint32_t> lv(200000); std::vector<std::uint64_t> h(200000); double b=now();
    std::uint64_t s=0; std::uint32_t mx=0; for(int i=0;i<200000;i++){ h[i]=i*12345ull; } double c=now();
    for(int i=0;i<200000;i++){ mx=std::max(mx,lv[i]); s+=mix(h[i]+i+1);} double d=now(); sink=s+mx;
    printf("state-zero %.3f ms  write %.3f ms  cksum %.3f ms\n", b-a, c-b, d-c);
  }
  for(int r=0;r<2;r++){
    printf("child 20MB free+exit %.3f  _exit %.3f  threads+_exit %.3f | 2MB %.3f %.3f\n", child_run(0,20<<20), child_run(1,20<<20), child_run(2,20<<20), child_run(0,2<<20), child_run(1,2<<20));
  }
  for(int r=0;r<3;r++){
    double a=now(); char* volatile m=(char*)malloc(20<<20); memset(m,1,20<<20); sink=m[12345]; double b=now(); free(m); double c=now();
    printf("20MB touch %.3f free %.3f\n", b-a, c-b);
  }
  for(int r=0;r<3;r++){
    std::atomic<int> go{0}; double a=now(); std::vector<std::thread> t; for(int i=0;i<12;i++) t.emplace_back([&]{while(!go.load()) ;}); double b=now(); go=1; for(auto&y:t)y.join(); double c=now();
    printf("spawn12-spin %.3f ms join %.3f ms\n", b-a, c-b);
  }
  printf("total %.3f ms\n", now()-T0);
}
