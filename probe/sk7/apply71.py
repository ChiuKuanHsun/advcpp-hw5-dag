# v70.cpp -> dag.cpp (v71): lockstep explicit-asm S3 aligned/cohort kernels + vector-only SMT sibling for single-chain LWs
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
    if (const char *e = std::getenv("DAG_XAMIN")) g_xamin = std::atoi(e);
    g_lwsib = std::getenv("DAG_NOLWSIB") == nullptr;\n''')
rep('static bool g_ly = true, g_ly12 = true, g_x24 = true;','static bool g_ly = true, g_ly12 = true, g_x24 = true, g_lwsib = true;')
rep('    std::vector<int> cpu_order, burn_cpus;','    std::vector<int> cpu_order, burn_cpus, sib_w; // sib_w[w]: the worker on the SMT sibling of worker w\'s CPU')
rep('''        if (cpu_order.size() < T || std::getenv("DAG_NOPIN")) cpu_order.clear();\n''','''        if (cpu_order.size() >= T)
            for (unsigned i = 0; i < T; ++i) {
                int w = -1;
                for (unsigned j = 0; j < T; ++j) if (j != i && key[cpu_order[j]] == key[cpu_order[i]]) { w = (int)j; break; }
                sib_w.push_back(w);
            }
        if (cpu_order.size() < T || std::getenv("DAG_NOPIN")) cpu_order.clear();\n''')
rep('''    auto worker = [&] {\n''','''    // v71: the SMT sibling of a single-chain latency worker runs vector lanes only (<= 16, Y4). Judge sk7: the LW chain
    // 2.75 -> 2.59 ns/round next to Y4 instead of S2V4 (the sibling's scalar imul / shrx compete with it for ALU1/2).
    std::vector<char> lw_sib(T, 0);
    if (g_lwsib && cfg.lw == 1 && cfg.isa == 3 && !cpu_order.empty() && sib_w.size() == T)
        for (int l = 0; l < nlw1; ++l) if (sib_w[l] >= nlw) lw_sib[sib_w[l]] = 1;
    auto worker = [&] {\n''')
rep('''        const int mycap = is_lw ? mylwcap : pair_s ? pair_ps : cfg.lw == 4 ? pair_pv : cap, myscap = is_lw ? mylws : scap;''',
'''        const bool lwsib = lw_sib[wid];
        const int mycap = is_lw ? mylwcap : pair_s ? pair_ps : cfg.lw == 4 ? pair_pv : lwsib ? std::min(cap, 16) : cap, myscap = is_lw ? mylws : scap;''')
rep('''            if (pair_s) return k; // the SMT sibling of a vector worker runs scalar chains only\n''','''            if (pair_s) return k; // the SMT sibling of a vector worker runs scalar chains only
            if (lwsib) return 0;\n''')
rep('''    if (std::getenv("DAG_CFGDBG")) std::fprintf(stderr, "cfg %d T %u lw %d burn %d ly %d %d\\n", best, T, cfg.lw, (int)burn, (int)g_ly, (int)ly12);\n''', '')
rep('''        for (int l = 0; l < nlw1; ++l) if (sib_w[l] >= nlw) lw_sib[sib_w[l]] = 1;\n''','''        for (int l = 0; l < nlw1; ++l) if (sib_w[l] >= nlw) lw_sib[sib_w[l]] = 1;
    if (std::getenv("DAG_CFGDBG")) std::fprintf(stderr, "cfg %d T %u lw %d burn %d ly %d %d xa %d lwsib %d\\n", best, T, cfg.lw, (int)burn, (int)g_ly, (int)ly12, g_xamin, (int)std::count(lw_sib.begin(), lw_sib.end(), 1));\n''')
open('dag.cpp','w',encoding='utf-8',newline='\n').write(s)
print('ok')
