# v68.cpp -> dag.cpp (v69): generic lockstep run_lsy<S, V> + lockstep kernels in 12-thread general workers
s=open('v68.cpp',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt, (s.count(a), a[:90])
    s=s.replace(a,b)
old=s[s.index('// ---- v68: lockstep ymm kernels'):s.index('static bool g_qold = false;\n')]
rep(old, open('probe/sk5/lsyc.inc',encoding='utf-8').read())
rep('{ if (nv <= 4) run_ly<1>(vl, steps); else run_ly<2>(vl, steps); }', 'run_lsy_sv(sl, 0, vl, (nv + 3) / 4, steps);')
rep('''                else if (nv <= 8 && ns <= 4 && relayout && zmm_s(ns + nv) == ns) run_mixed8_sv(sl, ns, vl, 1, steps);''',
'''                else if (ly12 && !is_lw && nv > 4 && run_lsy_sv(sl, ns, vl, (nv + 3) / 4, steps)) {}
                else if (nv <= 8 && ns <= 4 && relayout && zmm_s(ns + nv) == ns) run_mixed8_sv(sl, ns, vl, 1, steps);''')
rep('''            if (((burn && k >= burn_k) || pair_ly) && !is_lw && k <= 8) return 0; // v68: LY1 / LY2 next to a busy sibling\n''',
'''            if (((burn && k >= burn_k) || pair_ly) && !is_lw && k <= 8) return 0; // v68: LY1 / LY2 next to a busy sibling
            if (ly12 && !is_lw && k >= 6 && k <= 14 && k != 10) return k == 9 || k == 13 ? 1 : k == 14 ? 2 : 0; // v69\n''')
rep('''    int burn_k = 6;''','''    // v69: 12 threads (SMT siblings busy): lockstep Y2 / S1Y2 / Y3 / S1Y3 / S2Y3 (/ Y4 / S1Y4) instead of run_mixedq
    const bool ly12 = g_ly && g_ly12 && !per_core && cfg.lw != 4 && cfg.isa == 3;
    int burn_k = 6;''')
rep('''    g_ly = std::getenv("DAG_NOLY") == nullptr;\n''','''    g_ly = std::getenv("DAG_NOLY") == nullptr;
    g_ly12 = std::getenv("DAG_NOLY12") == nullptr;\n''')
rep('''"cfg %d T %u lw %d burn %d ly %d\\n", best, T, cfg.lw, (int)burn, (int)g_ly);''','''"cfg %d T %u lw %d burn %d ly %d %d\\n", best, T, cfg.lw, (int)burn, (int)g_ly, (int)ly12);''')
open('dag.cpp','w',encoding='utf-8',newline='\n').write(s)
print('ok')
