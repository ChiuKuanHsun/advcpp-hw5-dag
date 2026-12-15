// Scheduling simulator for equal-cost graphs: compares batch policies under a per-thread step model.
#include <bits/stdc++.h>
using namespace std;
using u32 = uint32_t; using u64 = uint64_t;

struct G { u32 n; vector<u32> oo, ot, io, ifr; vector<u32> cost; };

static G build(u32 n, vector<pair<u32,u32>> &E, vector<u32> cost) {
    G g; g.n = n; g.cost = cost;
    g.oo.assign(n + 1, 0); g.io.assign(n + 1, 0);
    for (auto [a, b] : E) { g.oo[a + 1]++; g.io[b + 1]++; }
    for (u32 i = 0; i < n; ++i) { g.oo[i + 1] += g.oo[i]; g.io[i + 1] += g.io[i]; }
    g.ot.resize(E.size()); g.ifr.resize(E.size());
    auto oc = g.oo, ic = g.io;
    for (auto [a, b] : E) { g.ot[oc[a]++] = b; g.ifr[ic[b]++] = a; }
    return g;
}
// layered: L layers of W, each vertex D distinct successors; span s>=1 layers with P(s)=geo(p) (p=1 -> next layer only)
static G gen_layered(u32 L, u32 W, u32 D, double p, u64 seed, u32 C) {
    mt19937_64 rng(seed);
    vector<pair<u32,u32>> E;
    for (u32 l = 0; l + 1 < L; ++l) for (u32 i = 0; i < W; ++i) {
        u32 u = l * W + i; set<u32> s;
        while (s.size() < D) {
            u32 sp = 1; while (p < 1 && (rng() % 1000000) / 1e6 > p && l + sp + 1 < L) ++sp;
            if (l + sp >= L) sp = L - 1 - l;
            s.insert((l + sp) * W + rng() % W);
        }
        for (u32 v : s) E.push_back({u, v});
    }
    return build(L * W, E, vector<u32>(L * W, C));
}
// window: each vertex picks D successors uniformly in (v, v+S]
static G gen_window(u32 n, u32 D, u32 S, u64 seed, u32 C) {
    mt19937_64 rng(seed);
    vector<pair<u32,u32>> E;
    for (u32 v = 0; v < n; ++v) { set<u32> s; u32 hi = min<u64>(n - 1, (u64)v + S); if (hi <= v) continue; u32 want = min<u32>(D, hi - v);
        while (s.size() < want) s.insert(v + 1 + rng() % (hi - v)); for (u32 x : s) E.push_back({v, x}); }
    return build(n, E, vector<u32>(n, C));
}
// random levels: each vertex gets a level in [0,L) (sorted by index); successors in strictly later levels, near ones preferred
static G gen_rlev(u32 n, u32 L, u32 D, double p, u64 seed, u32 C) {
    mt19937_64 rng(seed);
    vector<u32> lev(n); for (auto &x : lev) x = rng() % L; sort(lev.begin(), lev.end());
    vector<u32> start(L + 1, 0); for (u32 v = 0; v < n; ++v) start[lev[v] + 1]++; for (u32 l = 0; l < L; ++l) start[l + 1] += start[l];
    vector<pair<u32,u32>> E;
    for (u32 v = 0; v < n; ++v) { if (lev[v] + 1 >= L) continue; set<u32> s; int tries = 0;
        while (s.size() < D && tries++ < 100) { u32 sp = 1; while ((rng() % 1000000) / 1e6 > p && lev[v] + sp + 1 < L) ++sp; u32 l2 = min(L - 1, lev[v] + sp);
            if (start[l2 + 1] == start[l2]) continue; s.insert(start[l2] + rng() % (start[l2 + 1] - start[l2])); }
        for (u32 x : s) E.push_back({v, x}); }
    return build(n, E, vector<u32>(n, C));
}

// prio: longest chain of predecessors incl. v (vertices still to come above v) -- highest first
static vector<u32> prio_of(const G &g, u32 &D) {
    vector<u32> pr(g.n); D = 0;
    for (u32 v = 0; v < g.n; ++v) { u32 b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, pr[g.ifr[e]]); pr[v] = b + 1; D = max(D, pr[v]); }
    return pr;
}
static double stepk(int k) { // ns per round for a thread with k aligned lanes (both SMT siblings similar)
    if (k <= 0) return 0;
    static const double X[] = {1, 4, 8, 12, 16, 19, 27, 35, 40}, Y[] = {2.6, 2.75, 3.0, 3.35, 3.9, 4.4, 6.09, 7.75, 8.9};
    for (int i = 0; i + 1 < 9; ++i) if (k <= X[i + 1]) return Y[i] + (Y[i + 1] - Y[i]) * (k - X[i]) / (X[i + 1] - X[i]);
    return 0.2215 * k;
}
static const double C_ROUNDS = 1048576;

// Policy A: async batches of up to K (current batch_sync); fair: take ceil(heap/idle) but at least minTake
static double polA(const G &g, int T, int K, bool fair, int minTake) {
    u32 D; auto pr = prio_of(g, D);
    vector<u32> pend(g.n); priority_queue<pair<u32,u32>> hp;
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) hp.push({pr[v], v}); }
    // events: (time, thread)
    priority_queue<pair<double,int>, vector<pair<double,int>>, greater<>> ev;
    vector<vector<u32>> batch(T); vector<int> idle; for (int i = 0; i < T; ++i) idle.push_back(i);
    double t = 0, mk = 0; u32 done = 0;
    auto dispatch = [&]() {
        // idle threads take work in order
        vector<int> still;
        int ni = idle.size();
        for (size_t q = 0; q < idle.size(); ++q) {
            int i = idle[q];
            if (hp.empty()) { still.push_back(i); continue; }
            int take = K;
            if (fair) { int rem = ni - (int)q; take = min<int>(K, max<int>(minTake, ((int)hp.size() + rem - 1) / rem)); }
            batch[i].clear();
            while ((int)batch[i].size() < take && !hp.empty()) { batch[i].push_back(hp.top().second); hp.pop(); }
            ev.push({t + C_ROUNDS * stepk(batch[i].size()) * 1e-9, i});
        }
        idle = still;
    };
    dispatch();
    while (done < g.n) {
        auto [te, i] = ev.top(); ev.pop(); t = te; mk = t;
        for (u32 v : batch[i]) { ++done; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) hp.push({pr[u], u}); } }
        batch[i].clear();
        idle.insert(idle.begin(), i); // the finishing thread grabs first
        dispatch();
    }
    return mk;
}
// Policy B: synchronous waves; top P = min(heap, T*K) by prio spread evenly over threads
static double polB(const G &g, int T, int K) {
    u32 D; auto pr = prio_of(g, D);
    vector<u32> pend(g.n); priority_queue<pair<u32,u32>> hp;
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) hp.push({pr[v], v}); }
    double t = 0; u32 done = 0; int waves = 0;
    while (done < g.n) {
        vector<u32> w; while ((int)w.size() < T * K && !hp.empty()) { w.push_back(hp.top().second); hp.pop(); }
        int k = (w.size() + T - 1) / T;
        t += C_ROUNDS * stepk(k) * 1e-9; ++waves;
        for (u32 v : w) { ++done; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) hp.push({pr[u], u}); } }
    }
    return t;
}
// Policy C: async multi-generation per thread (rate model). Thread i holds gens (count, remaining rounds).
// A thread starts a new gen when it has >= minNew free lanes (cap K) and < Gmax gens, taking min(free, fair share).
static double polC(const G &g, int T, int K, int Gmax, int minNew) {
    u32 D; auto pr = prio_of(g, D);
    vector<u32> pend(g.n); priority_queue<pair<u32,u32>> hp;
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) hp.push({pr[v], v}); }
    struct Gen { vector<u32> vs; double rem; };
    vector<vector<Gen>> th(T);
    double t = 0; u32 done = 0;
    auto lanes = [&](int i) { int k = 0; for (auto &x : th[i]) k += x.vs.size(); return k; };
    auto fill = [&]() {
        // round-robin: threads with most free capacity first
        for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < T && !hp.empty(); ++i) {
            int k = lanes(i), fr = K - k;
            if ((int)th[i].size() >= Gmax || fr < (th[i].empty() ? 1 : minNew)) continue;
            int idleThreads = 0; for (int j = 0; j < T; ++j) if (th[j].empty()) ++idleThreads;
            Gen gnew; gnew.rem = C_ROUNDS;
            int take = fr;
            while ((int)gnew.vs.size() < take && !hp.empty()) { gnew.vs.push_back(hp.top().second); hp.pop(); }
            th[i].push_back(gnew);
        }
    };
    fill();
    while (done < g.n) {
        // next completion: min over gens of rem*step(k_thread)
        double dt = 1e300; for (int i = 0; i < T; ++i) { int k = lanes(i); for (auto &x : th[i]) dt = min(dt, x.rem * stepk(k) * 1e-9); }
        if (dt == 1e300) { fprintf(stderr, "stuck\n"); exit(1); }
        t += dt;
        for (int i = 0; i < T; ++i) { int k = lanes(i); double st = stepk(k) * 1e-9;
            for (size_t q = 0; q < th[i].size();) { auto &x = th[i][q]; x.rem -= dt / st;
                if (x.rem < 1e-6) { for (u32 v : x.vs) { ++done; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) hp.push({pr[u], u}); } } th[i].erase(th[i].begin() + q); }
                else ++q; } }
        fill();
    }
    return t;
}
static void report(const char *nm, const G &g) {
    u32 D; auto pr = prio_of(g, D); u32 sinks = 0; for (u32 v = 0; v < g.n; ++v) sinks += g.oo[v + 1] == g.oo[v];
    double lb = max(g.n * C_ROUNDS * 0.01846e-9, D * C_ROUNDS * 2.6e-9);
    printf("%-14s n=%u m=%zu D=%u n/D=%.0f sinks=%u lb=%.3f\n", nm, g.n, g.ot.size(), D, (double)g.n / D, sinks, lb);
    printf("   A35 %.3f  A35fair %.3f  A24 %.3f  B35 %.3f  B30 %.3f  C35g2 %.3f  C35g3 %.3f  C35g2m8 %.3f\n",
        polA(g, 12, 35, false, 1), polA(g, 12, 35, true, 8), polA(g, 12, 24, false, 1), polB(g, 12, 35), polB(g, 12, 30),
        polC(g, 12, 35, 2, 4), polC(g, 12, 35, 3, 4), polC(g, 12, 35, 2, 8));
    fflush(stdout);
}
int main() {
    const u32 C = 1048576;
    report("lay64x1024", gen_layered(64, 1024, 6, 1.0, 1, C));
    report("lay115x570", gen_layered(115, 570, 6, 1.0, 2, C));
    report("lay86x762", gen_layered(86, 762, 6, 1.0, 3, C));
    report("layg115", gen_layered(115, 570, 6, 0.5, 4, C));
    report("rlev120", gen_rlev(65536, 120, 6, 0.6, 5, C));
    report("rlev90", gen_rlev(65536, 90, 6, 0.6, 6, C));
    report("rlev150", gen_rlev(65536, 150, 6, 0.3, 7, C));
}
