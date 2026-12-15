// Judge hardware probe: prints CPU topology + mix-kernel throughput. Ignores stdin.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <atomic>
#include <string>
#include <sched.h>
constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
static inline std::uint64_t mix(std::uint64_t x){x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
template<int N> __attribute__((noinline)) std::uint64_t run(std::uint32_t steps, std::uint64_t s){std::uint64_t x[N],b[N];for(int i=0;i<N;i++){x[i]=s+i*12345;b[i]=GOLDEN+i*7;}
 for(std::uint32_t r=0;r<steps;r++){
#pragma GCC unroll 8
  for(int i=0;i<N;i++)x[i]=mix(x[i]+b[i]+r);}
 std::uint64_t o=0;for(int i=0;i<N;i++)o^=x[i];return o;}
static std::uint64_t runK(int k,std::uint32_t s,std::uint64_t z){switch(k){case 1:return run<1>(s,z);case 2:return run<2>(s,z);case 3:return run<3>(s,z);case 4:return run<4>(s,z);case 5:return run<5>(s,z);case 6:return run<6>(s,z);case 7:return run<7>(s,z);case 8:return run<8>(s,z);case 10:return run<10>(s,z);case 12:return run<12>(s,z);}return 0;}
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void cat(const char*p,int maxl=4){FILE*f=fopen(p,"r");if(!f){printf("%s: (none)\n",p);return;}char l[512];int n=0;while(n<maxl&&fgets(l,sizeof l,f)){printf("%s: %s",p,l);n++;}fclose(f);}
std::atomic<std::uint64_t> sink;
int main(){
 cpu_set_t set; sched_getaffinity(0,sizeof set,&set);
 printf("hw_concurrency=%u affinity=%d\n",std::thread::hardware_concurrency(),CPU_COUNT(&set));
 printf("affinity_cpus:");for(int i=0;i<1024;i++)if(CPU_ISSET(i,&set))printf(" %d",i);printf("\n");
 cat("/sys/fs/cgroup/cpu.max");cat("/sys/fs/cgroup/cpuset.cpus.effective");cat("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
 {FILE*f=fopen("/proc/cpuinfo","r");char l[512];int shown=0;if(f){while(fgets(l,sizeof l,f)){if((!strncmp(l,"model name",10)||!strncmp(l,"siblings",8)||!strncmp(l,"cpu cores",9)||!strncmp(l,"cpu MHz",7)||!strncmp(l,"flags",5))&&shown<6){ if(!strncmp(l,"flags",5)){printf("has avx512dq=%d avx2=%d bmi2=%d\n",!!strstr(l," avx512dq"),!!strstr(l," avx2"),!!strstr(l," bmi2"));} else printf("%s",l); shown++;}}fclose(f);}}
 for(int i=0;i<1024;i++)if(CPU_ISSET(i,&set)){char p[128];snprintf(p,sizeof p,"/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",i);cat(p,1);}
 // single-thread kernel latency
 for(int k:{1,2,3,4,5,6,8,10,12}){std::uint32_t s=30000000;double a=now();sink^=runK(k,s,1);double b=now();printf("ST K=%2d %.3f ns/step %.3f ns/round\n",k,(b-a)*1e9/s,(b-a)*1e9/s/k);}
 // multi-thread throughput: T threads x K lanes, fixed rounds per lane
 int C=CPU_COUNT(&set);
 for(int T:{C/2>0?C/2:1,C,C*2}) for(int k:{4,6,8,10}){
   std::uint32_t s=20000000; std::vector<std::thread> th; double a=now();
   for(int t=0;t<T;t++)th.emplace_back([&,t]{sink^=runK(k,s,t+1);});
   for(auto&x:th)x.join(); double b=now();
   double rounds=(double)T*k*s; printf("MT T=%2d K=%2d wall %.3fs  %.4f ns/round aggregate  (%.3f ns/round/thread)\n",T,k,b-a,(b-a)*1e9/rounds,(b-a)*1e9/rounds*T);
 }
 return 0;
}
