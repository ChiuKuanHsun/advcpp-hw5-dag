# v65.cpp -> dag.cpp (v68): lockstep LY kernels + burners (cfg 8) + LY in pair vector workers
s=open('v65.cpp',encoding='utf-8').read()
ly=open('probe/sk4/ly_compact.inc',encoding='utf-8').read()
def rep(a,b):
    global s
    assert s.count(a)==1, a[:80]
    s=s.replace(a,b)
rep('static bool g_qold = false;\n', ly + 'static bool g_qold = false;\n')
rep('''        cpu_order.insert(cpu_order.end(), rest.begin(), rest.end());
        if (cfg.lw == 2 && !cpu_order.empty()) {''','''        cpu_order.insert(cpu_order.end(), rest.begin(), rest.end());
        // v68: SMT sibling of each of the first T workers' CPUs (burner threads in per-core mode)
        for (unsigned i = 0; i < T && i < cpu_order.size(); ++i) {
            int sb = -1;
            for (int c : allowed) if (c != cpu_order[i] && key[c] == key[cpu_order[i]]) { sb = c; break; }
            burn_cpus.push_back(sb);
        }
        if (cfg.lw == 2 && !cpu_order.empty()) {''')
rep('''    std::vector<int> cpu_order;
    {
        cpu_set_t set;''','''    std::vector<int> cpu_order, burn_cpus;
    {
        cpu_set_t set;''')
rep('''    const bool zmm_ok = relayout_ok && avx512 && !std::getenv("DAG_NOZMM");\n''','''    const bool zmm_ok = relayout_ok && avx512 && !std::getenv("DAG_NOZMM");
    // v68 "burners": in the 6-thread 2-ymm layout (cfg 8, latency-bound graphs like test 10) every worker's SMT
    // sibling runs a dummy scalar chain. With a busy sibling the lockstep LY2 kernel steps 2.55 ns vs 2.60 for Z1u2
    // alone (judge sk4); the workers then keep all k <= 8 lanes in LY1 / LY2.
    bool burn = g_ly && cfg.isa == 3 && cfg.threads_kind == 1 && cfg.s == 0 && cfg.v == 2 && cfg.lw == 0 && relayout_ok &&
                T == physical && physical < logical && !cpu_order.empty() && burn_cpus.size() >= T &&
                std::find(burn_cpus.begin(), burn_cpus.begin() + T, -1) == burn_cpus.begin() + T;
    if (std::getenv("DAG_BURN")) burn = g_ly && relayout_ok && !cpu_order.empty() && burn_cpus.size() >= T && std::find(burn_cpus.begin(), burn_cpus.begin() + T, -1) == burn_cpus.begin() + T; // tests
    if (std::getenv("DAG_NOBURN")) burn = false;
    int burn_k = 6; // judge sk4: <= 5 lanes run faster alone (pY1 2.50-2.51 / S1Y1) than next to a busy sibling (2.55)
    if (const char *e = std::getenv("DAG_BURNK")) burn_k = std::atoi(e);
    std::unique_ptr<std::atomic<unsigned>[]> burn_on(new std::atomic<unsigned>[T]);
    for (unsigned i = 0; i < T; ++i) burn_on[i].store(0, std::memory_order_relaxed);
    if (std::getenv("DAG_CFGDBG")) std::fprintf(stderr, "cfg %d T %u lw %d burn %d ly %d\\n", best, T, cfg.lw, (int)burn, (int)g_ly);
''')
rep('''            if (pair_s) return k; // the SMT sibling of a vector worker runs scalar chains only\n''','''            if (pair_s) return k; // the SMT sibling of a vector worker runs scalar chains only
            if (((burn && k >= burn_k) || pair_ly) && !is_lw && k <= 8) return 0; // v68: LY1 / LY2 next to a busy sibling\n''')
rep('''            else if (cfg.isa == 3) {
                if (nv <= 8 && ns <= 4 && relayout && zmm_s(ns + nv) == ns) run_mixed8_sv(sl, ns, vl, 1, steps);''','''            else if (cfg.isa == 3) {
                if (burn && wid < T) { // v68: the sibling burns only while this worker holds >= burn_k lanes
                    const unsigned want = ns + nv >= burn_k;
                    if (want != burn_on[wid].load(std::memory_order_relaxed)) {
                        burn_on[wid].store(want, std::memory_order_relaxed);
                        if (want) syscall(SYS_futex, reinterpret_cast<unsigned *>(&burn_on[wid]), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
                    }
                }
                if (ns == 0 && nv <= 8 && ((burn && nv >= burn_k) || pair_ly)) { if (nv <= 4) run_ly<1>(vl, steps); else run_ly<2>(vl, steps); }
                else if (nv <= 8 && ns <= 4 && relayout && zmm_s(ns + nv) == ns) run_mixed8_sv(sl, ns, vl, 1, steps);''')
rep('''    std::vector<std::thread> threads;
    for (unsigned i = 1; i < T; ++i) threads.emplace_back(worker);
    worker();
    for (auto &t : threads) t.join();
    g_ck_sum = ck_sum.load();''','''    std::atomic<bool> burn_stop{false};
    std::vector<std::thread> burners;
    if (burn)
        for (unsigned i = 0; i < T; ++i)
            burners.emplace_back([&burn_stop, &on = burn_on[i], c = burn_cpus[i]] {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(c, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                std::uint64_t x = (std::uint64_t)c, b = GOLDEN;
                while (!burn_stop.load(std::memory_order_relaxed)) {
                    if (!on.load(std::memory_order_relaxed)) {
                        syscall(SYS_futex, reinterpret_cast<unsigned *>(&on), FUTEX_WAIT_PRIVATE, 0u, nullptr, nullptr, 0);
                        continue;
                    }
                    for (std::uint32_t r = 0; r < 4096; ++r) x = mix(x + b + r);
                    b += 4096;
                    asm volatile("" : "+r"(x));
                }
            });
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < T; ++i) threads.emplace_back(worker);
    worker();
    for (auto &t : threads) t.join();
    burn_stop.store(true, std::memory_order_relaxed);
    for (unsigned i = 0; i < T && burn; ++i) {
        burn_on[i].store(1, std::memory_order_relaxed);
        syscall(SYS_futex, reinterpret_cast<unsigned *>(&burn_on[i]), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    }
    for (auto &t : burners) t.join();
    g_ck_sum = ck_sum.load();''')
rep('''    if (const char *e = std::getenv("DAG_PS")) pair_ps = std::clamp(std::atoi(e), 1, 3);\n''', '''    if (const char *e = std::getenv("DAG_PS")) pair_ps = std::clamp(std::atoi(e), 1, 3);
    // v68: LY in the vector workers only for the wide 8 + 2 pair layout (judge up77: c121 -3%; the narrow 5 + 1 layout
    // c111 +5.7%: its scalar siblings idle often and LY2 alone is slower than S1Y1 / Y1)
    const bool pair_ly = cfg.lw == 4 && g_ly && pair_pv == 8 && !std::getenv("DAG_NOPLY");
''')
rep('    g_z1old = std::getenv("DAG_Z1OLD") != nullptr;\n','    g_z1old = std::getenv("DAG_Z1OLD") != nullptr;\n    g_ly = std::getenv("DAG_NOLY") == nullptr;\n')
open('dag.cpp','w',encoding='utf-8').write(s)
print('ok')
