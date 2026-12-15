// ---- v58: cost-banded cohorts for unequal costs ----
// The aligned kernel (one shared round counter, 9 instead of 10 vector uops per round) needs every vector lane to
// be at the same round, i.e. started together. With unequal costs a batch started together finishes spread out
// and leaves holes, so each worker takes a COHORT: the highest-priority ready vertex plus the ready vertices
// closest to it in cost (log-cost buckets), all at round 0 in up to 8 ymm vectors. Finished lanes are compacted
// out; when the few stragglers fit, they move to 3 independent scalar lanes (own round counter each) and a new
// cohort starts. The scalar lanes are refilled one by one with the highest-priority ready vertices, which keeps
// the critical path moving. No barriers: every worker picks from one spin-locked pool. Simulation (sim/sim3):
// test-9-like 1.389 -> 1.275 s, test-8-like 1.389 -> 1.315 s (aligned bound 1.269).
template <int S, int V, int U>
__attribute__((target("avx512f,avx512dq,avx512vl"))) static void run_cohort(std::uint64_t *xs, std::uint64_t *bs, std::uint64_t *xv,
                                                                             std::uint32_t steps, std::uint64_t vb0) {
    std::uint64_t x[S > 0 ? S : 1], b[S > 0 ? S : 1];
    __m256i vx[V > 0 ? V : 1];
    for (int i = 0; i < S; ++i) { x[i] = xs[i]; b[i] = bs[i]; }
    for (int j = 0; j < V; ++j) vx[j] = _mm256_loadu_si256((const __m256i *)(xv + 4 * j));
    __m256i vB = _mm256_set1_epi64x((long long)vb0);
    const __m256i one = _mm256_set1_epi64x(1);
    std::uint64_t c30 = 30, c27 = 27, c31 = 31, m1 = 0xBF58476D1CE4E5B9ULL, m2 = 0x94D049BB133111EBULL;
    asm volatile("" : "+r"(c30), "+r"(c27), "+r"(c31), "+r"(m1), "+r"(m2));
    std::uint32_t r = 0;
    for (; r + U <= steps; r += U) {
#pragma GCC unroll 8
        for (int u = 0; u < U; ++u) {
#pragma GCC unroll 8
            for (int j = 0; j < V; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], vB));
            vB = _mm256_add_epi64(vB, one);
#pragma GCC unroll 4
            for (int i = 0; i < S; ++i) x[i] = mix_shrx(x[i] + (b[i] + u), c30, c27, c31, m1, m2);
        }
#pragma GCC unroll 4
        for (int i = 0; i < S; ++i) b[i] += U;
    }
    for (; r < steps; ++r) {
        for (int j = 0; j < V; ++j) vx[j] = vmixq(_mm256_add_epi64(vx[j], vB));
        vB = _mm256_add_epi64(vB, one);
        for (int i = 0; i < S; ++i) { x[i] = mix(x[i] + b[i]); ++b[i]; }
    }
    for (int i = 0; i < S; ++i) { xs[i] = x[i]; bs[i] = b[i]; }
    for (int j = 0; j < V; ++j) _mm256_storeu_si256((__m256i *)(xv + 4 * j), vx[j]);
}
static void run_cohort_sv(int s, int v, std::uint64_t *xs, std::uint64_t *bs, std::uint64_t *xv, std::uint32_t steps, std::uint64_t vb0) {
#define CO(S_, V_) case (S_) * 16 + (V_): run_cohort<S_, V_, 4>(xs, bs, xv, steps, vb0); break;
#define CO4(V_) CO(0, V_) CO(1, V_) CO(2, V_) CO(3, V_)
    switch (s * 16 + v) {
        CO(1, 0) CO(2, 0) CO(3, 0)
        CO4(1) CO4(2) CO4(3) CO4(4) CO4(5) CO4(6) CO4(7) CO4(8)
    default: std::abort();
    }
#undef CO4
#undef CO
}
#ifndef CS_RCP
#define CS_RCP 350 // total / critical path (rounds) required: tests 8/9 have 542/1149, cp-bound 6/7/10 have 161/96/43
#endif
#ifndef CS_RN
#define CS_RN 250 // n / depth required
#endif
static bool cohort_sync(const Graph &g, State &state) {
    const std::uint32_t n = g.n;
    if (n == 0 || std::getenv("DAG_NOCS")) return false;
    if (!(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
          __builtin_cpu_supports("bmi2")))
        return false;
    const bool force = std::getenv("DAG_CS") != nullptr;
    std::vector<std::uint64_t> tail(n); // rounds still to come after v on its longest chain (incl. v)
    std::uint64_t total = 0, cp = 0;
    std::uint32_t D = 0;
    {
        std::vector<std::uint32_t> dep(n);
        for (std::uint32_t v = 0; v < n; ++v) {
            std::uint64_t b = 0;
            std::uint32_t d = 0;
            for (auto e = g.in_off[v]; e < g.in_off[v + 1]; ++e) { b = std::max(b, tail[g.in_from[e]]); d = std::max(d, dep[g.in_from[e]]); }
            tail[v] = b + g.cost[v] + 64;
            dep[v] = d + 1;
            total += g.cost[v];
            cp = std::max(cp, tail[v]);
            D = std::max(D, dep[v]);
        }
    }
    double rcp = CS_RCP, rn = CS_RN;
    if (const char *e = std::getenv("DAG_CSRCP")) rcp = std::atof(e);
    if (const char *e = std::getenv("DAG_CSRN")) rn = std::atof(e);
    if (!force && ((double)total < rcp * (double)cp || (double)n < rn * D)) return false;
    std::vector<int> cpus;
    {
        cpu_set_t set;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &set)) cpus.push_back(c);
    }
    unsigned T = cpus.empty() ? std::max(1u, std::thread::hardware_concurrency()) : (unsigned)cpus.size();
    if (unsigned e = parse_env_threads()) T = e;
    if (g_force_threads) T = g_force_threads;
    if (T < 2) return false;
    if (!cpus.empty() && T > cpus.size()) return false; // idle workers spin
    if (std::getenv("DAG_NOPIN")) cpus.clear();
    int CV = 32; // cohort lanes (8 ymm)
    if (const char *e = std::getenv("DAG_CSV")) CV = std::clamp(std::atoi(e), 1, 32);
    int SN = 3; // independent scalar lanes
    if (const char *e = std::getenv("DAG_CSS")) SN = std::clamp(std::atoi(e), 0, 3);
    const bool hold = std::getenv("DAG_CSHOLD") != nullptr; // keep scalar slots free for small leftover cohorts
    // ready pool: max-heap by tail (anchors, highest priority) + log-cost buckets (cohort members); lazy deletion
    constexpr int NB = 1024;
    std::vector<std::uint16_t> bkt(n);
    for (std::uint32_t v = 0; v < n; ++v)
        bkt[v] = (std::uint16_t)(g.cost[v] ? std::min(NB - 1, (int)(std::log2((double)g.cost[v]) * 32.0)) : 0);
    std::vector<std::pair<std::uint64_t, std::uint32_t>> heap;
    heap.reserve(n);
    std::vector<std::vector<std::uint32_t>> bk(NB);
    std::uint64_t ne[NB / 64] = {};
    std::vector<std::uint8_t> taken(n, 0);
    std::atomic<int> live{0};
    std::atomic<bool> lk{false};
    std::atomic<std::uint32_t> done{0};
    std::unique_ptr<std::atomic<std::uint32_t>[]> pending(new std::atomic<std::uint32_t>[n]);
    int nlive = 0; // under lk
    auto push = [&](std::uint32_t v) {
        heap.push_back({tail[v], v});
        std::push_heap(heap.begin(), heap.end());
        const int b = bkt[v];
        bk[b].push_back(v);
        ne[b >> 6] |= 1ULL << (b & 63);
        ++nlive;
    };
    auto take_top = [&]() -> int {
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end());
            const std::uint32_t v = heap.back().second;
            heap.pop_back();
            if (!taken[v]) { taken[v] = 1; --nlive; return (int)v; }
        }
        return -1;
    };
    // nearest non-empty bucket at or above b / at or below b (-1 / NB if none)
    auto up = [&](int b) -> int {
        for (int w = b >> 6; w < NB / 64; ++w) {
            std::uint64_t m = ne[w];
            if (w == (b >> 6)) m &= ~0ULL << (b & 63);
            if (m) return w * 64 + __builtin_ctzll(m);
        }
        return NB;
    };
    auto down = [&](int b) -> int {
        for (int w = b >> 6; w >= 0; --w) {
            std::uint64_t m = ne[w];
            if (w == (b >> 6) && (b & 63) != 63) m &= (2ULL << (b & 63)) - 1;
            if (m) return w * 64 + 63 - __builtin_clzll(m);
        }
        return -1;
    };
    auto take_near = [&](int b0) -> int {
        for (;;) {
            const int a = up(b0), c = down(b0);
            if (a == NB && c < 0) return -1;
            const int b = (a == NB || (c >= 0 && b0 - c <= a - b0)) ? c : a;
            auto &q = bk[b];
            while (!q.empty()) {
                const std::uint32_t v = q.back();
                q.pop_back();
                if (!taken[v]) {
                    if (q.empty()) ne[b >> 6] &= ~(1ULL << (b & 63));
                    taken[v] = 1;
                    --nlive;
                    return (int)v;
                }
            }
            ne[b >> 6] &= ~(1ULL << (b & 63));
        }
    };
    for (std::uint32_t v = 0; v < n; ++v) {
        const std::uint32_t d = g.out_off[v + 1] - g.out_off[v];
        pending[v].store(d, std::memory_order_relaxed);
        if (d == 0) push(v);
    }
    live.store(nlive, std::memory_order_relaxed);
    std::atomic<std::uint64_t> ck_sum{0};
    std::atomic<std::uint32_t> ck_max{0};
    std::atomic<std::uint64_t> st_coh{0}, st_lanes{0};
    auto work = [&](unsigned i) {
        if (!cpus.empty()) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpus[i], &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        }
        std::uint64_t ck = 0, ncoh = 0, nlanes = 0;
        std::uint32_t lvmax = 0;
        int ns = 0, kc = 0;
        std::uint32_t sv[4], slv[4], srem[4];
        alignas(64) std::uint64_t sx[4], sb[4];
        std::uint32_t cv[32], clv[32], crem[32];
        alignas(64) std::uint64_t xv[32];
        std::uint32_t cr = 0;
        std::vector<std::uint32_t> newly;
        newly.reserve(1024);
        int pick[36];
        auto start = [&](std::uint32_t v, std::uint32_t &level, std::uint64_t &x) {
            level = 0;
            x = g.seed[v] ^ ((std::uint64_t(v) + 1) * GOLDEN);
            for (auto e = g.out_off[v]; e < g.out_off[v + 1]; ++e) {
                const auto s2 = g.out_to[e];
                level = std::max(level, state.level[s2] + 1);
                x ^= state.hash[s2];
            }
        };
        auto finish = [&](std::uint32_t v, std::uint32_t level, std::uint64_t x) {
            state.level[v] = level;
            state.hash[v] = x;
            ck += mix(x + std::uint64_t(v) + 1);
            lvmax = std::max(lvmax, level);
            for (auto e = g.in_off[v]; e < g.in_off[v + 1]; ++e) {
                const auto u = g.in_from[e];
                if (pending[u].fetch_sub(1, std::memory_order_acq_rel) == 1) newly.push_back(u);
            }
        };
        for (;;) {
            if (kc > 0 && kc + ns <= SN) { // stragglers fit in the scalar lanes
                for (int q = 0; q < kc; ++q) { sv[ns] = cv[q]; slv[ns] = clv[q]; sx[ns] = xv[q]; sb[ns] = GOLDEN + cr; srem[ns] = crem[q]; ++ns; }
                kc = 0;
            }
            const bool needC = kc == 0;
            const int sgoal = hold && kc > 0 && kc <= SN ? SN - kc : SN;
            const bool needS = ns < sgoal;
            if (!newly.empty() || ((needC || needS) && live.load(std::memory_order_relaxed) > 0)) {
                while (lk.exchange(true, std::memory_order_acquire)) _mm_pause();
                for (std::uint32_t u : newly) push(u);
                newly.clear();
                int np = 0, nc = 0;
                if (needC && nlive > 0) {
                    const int a = take_top();
                    pick[np++] = a;
                    const int b0 = bkt[a];
                    while (np < CV && nlive > 0) pick[np++] = take_near(b0);
                    nc = np;
                }
                while (ns + (np - nc) < sgoal && nlive > 0) pick[np++] = take_top();
                live.store(nlive, std::memory_order_relaxed);
                lk.store(false, std::memory_order_release);
                if (nc) { ++ncoh; nlanes += nc; cr = 0; }
                for (int q = 0; q < np; ++q) {
                    const std::uint32_t v = (std::uint32_t)pick[q];
                    std::uint32_t level;
                    std::uint64_t x;
                    start(v, level, x);
                    if (q < nc) { cv[kc] = v; clv[kc] = level; xv[kc] = x; crem[kc++] = g.cost[v]; }
                    else { sv[ns] = v; slv[ns] = level; sx[ns] = x; sb[ns] = GOLDEN; srem[ns++] = g.cost[v]; }
                }
            }
            if (kc == 0 && ns == 0) {
                if (done.load(std::memory_order_acquire) == n) break;
                _mm_pause();
                continue;
            }
            std::uint32_t steps = ~0u;
            for (int q = 0; q < kc; ++q) steps = std::min(steps, crem[q]);
            for (int q = 0; q < ns; ++q) steps = std::min(steps, srem[q]);
            const int nv = (kc + 3) / 4;
            for (int q = kc; q < 4 * nv; ++q) xv[q] = 0;
            if (steps) run_cohort_sv(ns, nv, sx, sb, xv, steps, GOLDEN + cr);
            cr += steps;
            std::uint32_t fin = 0;
            int k2 = 0;
            for (int q = 0; q < kc; ++q) {
                if (crem[q] == steps) { finish(cv[q], clv[q], xv[q]); ++fin; continue; }
                cv[k2] = cv[q]; clv[k2] = clv[q]; xv[k2] = xv[q]; crem[k2++] = crem[q] - steps;
            }
            kc = k2;
            k2 = 0;
            for (int q = 0; q < ns; ++q) {
                if (srem[q] == steps) { finish(sv[q], slv[q], sx[q]); ++fin; continue; }
                sv[k2] = sv[q]; slv[k2] = slv[q]; sx[k2] = sx[q]; sb[k2] = sb[q]; srem[k2++] = srem[q] - steps;
            }
            ns = k2;
            done.fetch_add(fin, std::memory_order_release);
        }
        ck_sum.fetch_add(ck, std::memory_order_relaxed);
        std::uint32_t cur = ck_max.load(std::memory_order_relaxed);
        while (lvmax > cur && !ck_max.compare_exchange_weak(cur, lvmax, std::memory_order_relaxed)) {}
        st_coh.fetch_add(ncoh, std::memory_order_relaxed);
        st_lanes.fetch_add(nlanes, std::memory_order_relaxed);
    };
    std::vector<std::thread> th;
    th.reserve(T - 1);
    for (unsigned i = 1; i < T; ++i) th.emplace_back(work, i);
    work(0);
    for (auto &t : th) t.join();
    if (done.load() != n) std::abort();
    if (std::getenv("DAG_CSDBG"))
        std::fprintf(stderr, "cs: T %u D %u n %u ratio %.0f cohorts %llu avg %.1f%c", T, D, n, (double)total / (double)cp,
                     (unsigned long long)st_coh.load(), (double)st_lanes.load() / std::max<std::uint64_t>(1, st_coh.load()), 10);
    g_ck_sum = ck_sum.load();
    g_ck_level = ck_max.load();
    g_ck_ok = true;
    return true;
}
