#include <chrono>
#include <cstdio>
#include <cstring>
int main(){ for(int k=0;k<3;k++){ auto a=std::chrono::steady_clock::now(); FILE*f=std::fopen("/proc/cpuinfo","r"); char line[4096]; int n=0; while(std::fgets(line,sizeof line,f)) n++; std::fclose(f); auto b=std::chrono::steady_clock::now();
 printf("cpuinfo %d lines %.3f ms%c",n,std::chrono::duration<double>(b-a).count()*1e3,10);} 
 auto a=std::chrono::steady_clock::now(); FILE*f=std::fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list","r"); char b2[64]={0}; if(f){std::fgets(b2,64,f);std::fclose(f);} auto b=std::chrono::steady_clock::now();
 printf("sysfs '%s' %.3f ms%c",strtok(b2,"\n"),std::chrono::duration<double>(b-a).count()*1e3,10); }
