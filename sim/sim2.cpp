// sim2: equal-cost scheduling with heterogeneous threads and lane stealing (rate model)
#include <bits/stdc++.h>
using namespace std;
using u32 = uint32_t; using u64 = uint64_t;
struct G { u32 n; vector<u32> oo, ot, io, ifr; };
static G build(u32 n, vector<pair<u32,u32>> &E) {
    G g; g.n = n; g.oo.assign(n + 1, 0); g.io.assign(n + 1, 0);
    for (auto [a, b] : E) { g.oo[a + 1]++; g.io[b + 1]++; }
    for (u32 i = 0; i < n; ++i) { g.oo[i + 1] += g.oo[i]; g.io[i + 1] += g.io[i]; }
    g.ot.resize(E.size()); g.ifr.resize(E.size()); auto oc = g.oo, ic = g.io;
    for (auto [a, b] : E) { g.ot[oc[a]++] = b; g.ifr[ic[b]++] = a; }
    return g;
}
static G gen_layered(u32 L, u32 W, u32 D, double p, u64 seed) {
    mt19937_64 rng(seed); vector<pair<u32,u32>> E;
    for (u32 l = 0; l + 1 < L; ++l) for (u32 i = 0; i < W; ++i) { u32 u = l * W + i; set<u32> s;
        while (s.size() < D) { u32 sp = 1; while (p < 1 && (rng() % 1000000) / 1e6 > p && l + sp + 1 < L) ++sp; s.insert((l + sp) * W + rng() % W); }
        for (u32 v : s) E.push_back({u, v}); }
    return build(L * W, E);
}
static G gen_rlev(u32 n, u32 L, u32 D, double p, u64 seed) {
    mt19937_64 rng(seed); vector<u32> lev(n); for (auto &x : lev) x = rng() % L; sort(lev.begin(), lev.end());
    vector<u32> st(L + 1, 0); for (u32 v = 0; v < n; ++v) st[lev[v] + 1]++; for (u32 l = 0; l < L; ++l) st[l + 1] += st[l];
    vector<pair<u32,u32>> E;
    for (u32 v = 0; v < n; ++v) { if (lev[v] + 1 >= L) continue; set<u32> s; int tr = 0;
        while (s.size() < D && tr++ < 100) { u32 sp = 1; while ((rng() % 1000000) / 1e6 > p && lev[v] + sp + 1 < L) ++sp; u32 l2 = min(L - 1, lev[v] + sp);
            if (st[l2 + 1] == st[l2]) continue; s.insert(st[l2] + rng() % (st[l2 + 1] - st[l2])); }
        for (u32 x : s) E.push_back({v, x}); }
    return build(n, E);
}
static vector<u32> prio_of(const G &g, u32 &D) { vector<u32> pr(g.n); D = 0;
    for (u32 v = 0; v < g.n; ++v) { u32 b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, pr[g.ifr[e]]); pr[v] = b + 1; D = max(D, pr[v]); } return pr; }
static double stepk(int k) {
    if (k <= 0) return 0;
    static const double X[] = {1, 4, 8, 12, 16, 19, 27, 35, 40}, Y[] = {2.6, 2.75, 3.0, 3.35, 3.9, 4.4, 6.09, 7.75, 8.9};
    for (int i = 0; i + 1 < 9; ++i) if (k <= X[i + 1]) return Y[i] + (Y[i + 1] - Y[i]) * (k - X[i]) / (X[i + 1] - X[i]);
    return 0.2215 * k;
}
static const double CR = 1048576;
static vector<double> SPD; // per-thread speed factor (1 = nominal)
static double NOISE = 0;   // per-batch relative speed noise (uniform +-)
static mt19937_64 nrng(99);
static double noise() { return 1.0 + NOISE * ((nrng() % 2000001) / 1e6 - 1.0); }

// Rate simulation. Thread state: lanes (vertex list, all at same progress), rem rounds, speed factor this batch.
// mode 0: async (take up to K when free). mode 1: sync waves. steal: idle threads split busy ones (async).
// stealMin: minimum remaining rounds for a split; stealLat: rounds until the victim honours it.
static double simulate(const G &g, int T, int K, int mode, bool steal, double stealLat, int *nsteal = nullptr) {
    u32 D; auto pr = prio_of(g, D);
    vector<u32> pend(g.n); priority_queue<pair<u32,u32>> hp;
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) hp.push({pr[v], v}); }
    struct Th { vector<u32> vs; double rem = 0, f = 1; };
    vector<Th> th(T);
    double t = 0; u32 done = 0; int steals = 0;
    auto rate = [&](int i) { return th[i].vs.empty() ? 0.0 : 1e9 / stepk(th[i].vs.size()) * SPD[i] * th[i].f; }; // rounds per s
    auto release = [&](int i) { for (u32 v : th[i].vs) { ++done; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) hp.push({pr[u], u}); } } th[i].vs.clear(); };
    auto take = [&](int i, int k) { th[i].vs.clear(); while ((int)th[i].vs.size() < k && !hp.empty()) { th[i].vs.push_back(hp.top().second); hp.pop(); } th[i].rem = CR; th[i].f = noise(); };
    if (mode == 1) {
        while (done < g.n) {
            vector<u32> w; while ((int)w.size() < T * K && !hp.empty()) { w.push_back(hp.top().second); hp.pop(); }
            double wt = 0;
            for (int i = 0; i < T; ++i) { th[i].vs.clear(); for (size_t q = i; q < w.size(); q += T) th[i].vs.push_back(w[q]); th[i].f = noise(); if (!th[i].vs.empty()) wt = max(wt, CR / rate(i)); }
            if (steal) { // perfect end-of-wave balancing: approx by total work / total rate when all threads busy
                double tot = 0, rs = 0; for (int i = 0; i < T; ++i) if (!th[i].vs.empty()) { tot += CR * th[i].vs.size(); rs += rate(i) * th[i].vs.size(); }
                wt = min(wt, max(tot / rs, CR / (1e9 / stepk(1))) * 1.003);
            }
            t += wt + 20e-6;
            for (int i = 0; i < T; ++i) release(i);
        }
        return t;
    }
    for (int i = 0; i < T; ++i) take(i, K);
    while (done < g.n) {
        double dt = 1e300; int who = -1;
        for (int i = 0; i < T; ++i) if (!th[i].vs.empty()) { double d = th[i].rem / rate(i); if (d < dt) { dt = d; who = i; } }
        t += dt;
        for (int i = 0; i < T; ++i) if (!th[i].vs.empty()) th[i].rem -= dt * rate(i);
        th[who].rem = 0;
        for (int i = 0; i < T; ++i) if (!th[i].vs.empty() && th[i].rem <= 1e-6) release(i);
        // idle threads take work; then steal
        for (int i = 0; i < T; ++i) if (th[i].vs.empty() && !hp.empty()) take(i, K);
        if (steal) {
            for (int j = 0; j < T; ++j) if (th[j].vs.empty()) {
                int best = -1; double bw = 0;
                for (int i = 0; i < T; ++i) if (th[i].vs.size() >= 2 && th[i].rem > 2 * stealLat) { double w = th[i].rem / rate(i); if (w > bw) { bw = w; best = i; } }
                if (best < 0) break;
                // victim continues stealLat rounds at old layout before splitting: approximate by charging the thief
                auto &V = th[best]; int give = V.vs.size() / 2;
                th[j].vs.assign(V.vs.end() - give, V.vs.end()); V.vs.resize(V.vs.size() - give);
                th[j].rem = V.rem; th[j].f = noise();
                ++steals;
            }
        }
    }
    if (nsteal) *nsteal = steals;
    return t;
}
static void report(const char *nm, const G &g) {
    u32 D; prio_of(g, D);
    printf("%-11s D=%u n/D=%.0f |", nm, D, (double)g.n / D);
    int ns = 0;
    double a = simulate(g, 12, 35, 0, false, 0), as = simulate(g, 12, 35, 0, true, 8192, &ns), b = simulate(g, 12, 35, 1, false, 0), bs = simulate(g, 12, 35, 1, true, 0);
    printf(" A %.3f  A+steal %.3f (%d)  B %.3f  B+steal %.3f\n", a, as, ns, b, bs);
    fflush(stdout);
}
int main(int argc, char **argv) {
    double spread = argc > 1 ? atof(argv[1]) : 0; NOISE = argc > 2 ? atof(argv[2]) : 0;
    SPD.assign(12, 1.0);
    for (int i = 0; i < 12; ++i) SPD[i] = 1.0 + spread * (0.5 - (i / 2) / 5.0); // cores spread +-spread/2
    printf("spread %.3f noise %.3f\n", spread, NOISE);
    report("lay64x1024", gen_layered(64, 1024, 6, 1.0, 1));
    report("lay115x570", gen_layered(115, 570, 6, 1.0, 2));
    report("lay86x762", gen_layered(86, 762, 6, 1.0, 3));
    report("layg115", gen_layered(115, 570, 6, 0.5, 4));
    report("rlev120", gen_rlev(65536, 120, 6, 0.6, 5));
    report("rlev150", gen_rlev(65536, 150, 6, 0.3, 7));
}
