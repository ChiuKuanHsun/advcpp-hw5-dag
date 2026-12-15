#include <bits/stdc++.h>
using namespace std; using u32=uint32_t;
int main(){ const u32 L=64,W=1024,n=L*W;
 for(double k:{10.0,11.0,12.0,13.0,14.0}){ mt19937_64 rng(777); auto U=[&](){return (rng()>>11)*0x1.0p-53;};
  vector<vector<u32>> succ(n);
  for(u32 l=0;l+1<L;++l)for(u32 i=0;i<W;++i){set<u32>s;while(s.size()<6)s.insert((l+1)*W+rng()%W);succ[l*W+i].assign(s.begin(),s.end());}
  vector<double>c(n);double tot=0;for(auto&x:c){x=exp2(k*U());tot+=x;} for(auto&x:c)x*=68719476736.0/tot;
  vector<double>sc=c;sort(sc.begin(),sc.end());vector<double>t(n);double cp=0;
  for(u32 v=n;v-->0;){double b=0;for(u32 s:succ[v])b=max(b,t[s]);t[v]=b+c[v];cp=max(cp,t[v]);}
  printf("k %.0f q10/q50 %.3f q50/max %.4f max %.2fe6 ratio %.1f\n",k,sc[n/10]/sc[n/2],sc[n/2]/sc.back(),sc.back()/1e6,68719476736.0/cp);}
}
