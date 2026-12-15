// stats < input : prints total cost, critical-path cost (in rounds), and ratio
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdint>
int main(){unsigned n,m;if(scanf("%u %u",&n,&m)!=2)return 1;std::vector<unsigned long long>c(n+1),cp(n+1,0);unsigned long long s,tot=0;
for(unsigned v=1;v<=n;v++){scanf("%llu %llu",&s,&c[v]);tot+=c[v];}
std::vector<std::vector<unsigned>>out(n+1);for(unsigned i=0;i<m;i++){unsigned u,v;scanf("%u %u",&u,&v);out[u].push_back(v);}
unsigned long long best=0;for(unsigned v=n;v>=1;v--){unsigned long long b=0;for(unsigned w:out[v])b=std::max(b,cp[w]);cp[v]=b+c[v];best=std::max(best,cp[v]);}
printf("total=%.3e cp=%.3e total/12=%.3e LB=%.3e\n",(double)tot,(double)best,tot/12.0,std::max(tot/12.0,(double)best));}
