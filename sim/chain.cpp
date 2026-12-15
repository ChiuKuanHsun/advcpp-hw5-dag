#include <bits/stdc++.h>
static inline uint64_t mix(uint64_t x){x=(x^(x>>30))*0xBF58476D1CE4E5B9ULL;x=(x^(x>>27))*0x94D049BB133111EBULL;return x^(x>>31);}
int main(){ auto a=std::chrono::steady_clock::now(); uint64_t x=1; for(uint32_t r=0;r<200000000;++r) x=mix(x+0x9E3779B97F4A7C15ULL+r);
 auto b=std::chrono::steady_clock::now(); printf("%.3f ns/round %llu\n", std::chrono::duration<double>(b-a).count()/2e8*1e9,(unsigned long long)(x&1)); }
