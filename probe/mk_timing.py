import sys
src,dst=sys.argv[1],sys.argv[2]
s=open(src,encoding='utf-8').read()
s=s.replace('std::unique_lock lk(mu);','std::unique_lock lk(mu); g_locks.fetch_add(1, std::memory_order_relaxed);')
s=s.replace('void solve(const Graph &g, State &state) {','static std::atomic<unsigned long> g_locks{0};\nvoid solve(const Graph &g, State &state) {',1)
i=s.rindex('int main()')
s=s[:i]+r'''#include <chrono>
static double nw(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(){ auto g=fast_read_graph(); double b=nw(); State st(g.n); solve(g,st); double c=nw();
 std::fprintf(stderr,"solve %.2f ms locks %lu%c",(c-b)*1e3,g_locks.load(),10); }
'''
open(dst,'w',encoding='utf-8',newline='\n').write(s)
