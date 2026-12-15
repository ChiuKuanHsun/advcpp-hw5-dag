# v70.cpp -> dag.cpp (v71): lockstep explicit-asm S3 aligned/cohort kernels (run_xa)
s=open('v70.cpp',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt, (s.count(a), a[:90])
    s=s.replace(a,b)
rep('static void run_aligned_sv(int s, int v, std::uint64_t *xs, std::uint64_t *xv, std::uint32_t steps, std::uint64_t round0) {\n',
    open('probe/sk7/xa.inc',encoding='utf-8').read()+
    'static void run_aligned_sv(int s, int v, std::uint64_t *xs, std::uint64_t *xv, std::uint32_t steps, std::uint64_t round0) {\n'
    '    if (s == 3 && run_xa_sv<false>(v, xs, nullptr, xv, steps, GOLDEN + round0)) return;\n')
rep('static void run_cohort_sv(int s, int v, std::uint64_t *xs, std::uint64_t *bs, std::uint64_t *xv, std::uint32_t steps, std::uint64_t vb0) {\n',
    'static void run_cohort_sv(int s, int v, std::uint64_t *xs, std::uint64_t *bs, std::uint64_t *xv, std::uint32_t steps, std::uint64_t vb0) {\n'
    '    if (s == 3 && run_xa_sv<true>(v, xs, bs, xv, steps, vb0)) return;\n')
rep('    g_x24 = std::getenv("DAG_NOX24") == nullptr;\n','''    g_x24 = std::getenv("DAG_NOX24") == nullptr;
    if (const char *e = std::getenv("DAG_XAMIN")) g_xamin = std::atoi(e);\n''')
rep('''"cfg %d T %u lw %d burn %d ly %d %d\\n", best, T, cfg.lw, (int)burn, (int)g_ly, (int)ly12);''','''"cfg %d T %u lw %d burn %d ly %d %d xa %d\\n", best, T, cfg.lw, (int)burn, (int)g_ly, (int)ly12, g_xamin);''')
open('dag.cpp','w',encoding='utf-8',newline='\n').write(s)
print('ok')
