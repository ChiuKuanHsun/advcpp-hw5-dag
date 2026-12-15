// sim7: "multi-rate scalar lanes". Every one of the 12 threads runs a vector-heavy throughput kernel (kv vector
// lanes, step from the aligned curve) plus nf fast scalar slots that advance several rounds per kernel
// iteration (latency bound, ~sf ns/round). Fast slots always hold the most critical work: the ready-pool top or a
// running vector lane (migration keeps progress). Compared with sim4's FW model (2 dedicated fast workers).
#include <bits/stdc++.h>
using namespace std;
using u32 = uint32_t; using u64 = uint64_t;
struct G { u32 n; vector<u32> oo, ot, io, ifr; vector<double> cost; };
static G build(u32 n, vector<pair<u32,u32>> &E, vector<double> c) {
    G g; g.n = n; g.cost = c; g.oo.assign(n + 1, 0); g.io.assign(n + 1, 0);
    for (auto [a, b] : E) { g.oo[a + 1]++; g.io[b + 1]++; }
    for (u32 i = 0; i < n; ++i) { g.oo[i + 1] += g.oo[i]; g.io[i + 1] += g.io[i]; }
    g.ot.resize(E.size()); g.ifr.resize(E.size()); auto oc = g.oo, ic = g.io;
    for (auto [a, b] : E) { g.ot[oc[a]++] = b; g.ifr[ic[b]++] = a; }
    return g;
}
static G gen6(int kind, u64 seed) {
    mt19937_64 rng(seed); auto U = [&]() { return (rng() >> 11) * 0x1.0p-53; };
    const u32 L = 64, W = 1024, n = L * W; vector<pair<u32,u32>> E;
    for (u32 l = 0; l + 1 < L; ++l) for (u32 i = 0; i < W; ++i) { set<u32> s; while (s.size() < 6) s.insert((l + 1) * W + rng() % W); for (u32 x : s) E.push_back({l * W + i, x}); }
    vector<double> c(n); normal_distribution<double> N(0, 1);
    for (auto &x : c) x = kind == 0 ? exp2(14.0 * U()) : (U() < 0.08 ? 2e6 + (9.4e6 - 2e6) * U() : min(9.4e6, 0.59e6 * exp(0.52 * N(rng))));
    double tot = 0; for (auto x : c) tot += x; for (auto &x : c) x = max(1.0, floor(x * 68719476736.0 / tot));
    return build(n, E, c);
}
// aligned (vector-heavy) kernel step for k lanes, judge-measured curve (same as sim4)
static double step_al(int k) {
    if (k <= 0) return 0;
    static const double X[] = {1, 4, 8, 12, 16, 19, 27, 35, 40}, Y[] = {2.6, 2.75, 3.0, 3.35, 3.9, 4.4, 6.09, 7.75, 8.9};
    for (int i = 0; i + 1 < 9; ++i) if (k <= X[i + 1]) return Y[i] + (Y[i + 1] - Y[i]) * (k - X[i]) / (X[i + 1] - X[i]);
    return 0.2215 * k;
}
struct Opt { int nf = 2; int K = 32; double sf = 2.8; double pen = 0.04; double genf = 1.04; int fthreads = 12; };
static double simulate(const G &g, const Opt &o) {
    const int T = 12;
    vector<double> tl(g.n); for (u32 v = 0; v < g.n; ++v) { double b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, tl[g.ifr[e]]); tl[v] = b + g.cost[v]; }
    vector<double> SPD(T); for (int i = 0; i < T; ++i) SPD[i] = 1.0 + 0.08 * (0.5 - (i % 6) / 5.0);
    vector<u32> pend(g.n);
    set<pair<double,u32>> bt;
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) bt.insert({tl[v], v}); }
    struct Ln { u32 v; double rem; };
    struct Th { vector<Ln> f, s; };
    vector<Th> th(T);
    auto nfi = [&](int i) { return i < o.fthreads ? o.nf : 0; };
    auto rtail = [&](const Ln &x) { return tl[x.v] - (g.cost[x.v] - x.rem); };
    auto vrate = [&](int i) { int k = th[i].s.size(); if (!k) return 0.0; double st = step_al(k) * o.genf * (1 + o.pen * th[i].f.size()); return 1e9 / st * SPD[i]; };
    auto frate = [&](int i) { return 1e9 / o.sf * SPD[i]; };
    auto fillall = [&]() {
        // fast slots: most critical of pool top and running vector lanes
        for (int i = 0; i < T; ++i) while ((int)th[i].f.size() < nfi(i)) {
            double best = bt.empty() ? -1 : bt.rbegin()->first; int bj = -1, bl = -1;
            for (int j = 0; j < T; ++j) for (int l = 0; l < (int)th[j].s.size(); ++l) { double r = rtail(th[j].s[l]); if (r > best) { best = r; bj = j; bl = l; } }
            if (bj >= 0) { th[i].f.push_back(th[bj].s[bl]); th[bj].s[bl] = th[bj].s.back(); th[bj].s.pop_back(); continue; }
            if (bt.empty()) break;
            u32 v = bt.rbegin()->second; bt.erase(prev(bt.end())); th[i].f.push_back({v, g.cost[v]});
        }
        for (int i = 0; i < T; ++i) while ((int)th[i].s.size() < o.K && !bt.empty()) { u32 v = bt.rbegin()->second; bt.erase(prev(bt.end())); th[i].s.push_back({v, g.cost[v]}); }
    };
    fillall();
    double t = 0; u32 done = 0;
    while (done < g.n) {
        double dt = 1e300;
        for (int i = 0; i < T; ++i) { double vr = vrate(i), fr = frate(i);
            for (auto &x : th[i].s) dt = min(dt, x.rem / vr);
            for (auto &x : th[i].f) dt = min(dt, x.rem / fr); }
        if (dt == 1e300) { fprintf(stderr, "stuck\n"); exit(1); }
        t += dt;
        for (int i = 0; i < T; ++i) { double vr = vrate(i), fr = frate(i);
            auto adv = [&](vector<Ln> &L, double r) { for (size_t q = 0; q < L.size();) { L[q].rem -= dt * r; if (L[q].rem <= 1e-6) { u32 v = L[q].v; ++done;
                for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) bt.insert({tl[u], u}); } L[q] = L.back(); L.pop_back(); } else ++q; } };
            adv(th[i].s, vr); adv(th[i].f, fr); }
        fillall();
    }
    return t;
}
int main(int argc, char **argv) {
    for (int kind : {0, 1}) {
        G g = gen6(kind, 4242);
        double cp = 0; for (u32 v = 0; v < g.n; ++v) { static vector<double> tl(g.n); double b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, tl[g.ifr[e]]); tl[v] = b + g.cost[v]; cp = max(cp, tl[v]); }
        printf("%s ratio %.0f  cp*2.6=%.3f  total*0.01846=%.3f\n", kind ? "t6q" : "t6k", 68719476736.0 / cp, cp * 2.6e-9, 68719476736.0 * 0.01846e-9);
        auto run = [&](const char *nm, Opt o) { printf("  %-34s %.3f\n", nm, simulate(g, o)); fflush(stdout); };
        { Opt o; o.nf = 0; o.K = 18; o.genf = 4.71 / step_al(18); run("S2V4-like, no fast (calib)", o); }
        { Opt o; o.nf = 0; o.K = 35; run("K35 no fast", o); }
        for (int nf : {1, 2, 3}) for (int K : {24, 32}) for (double sf : {2.7, 3.0, 3.4}) for (double pen : {0.03, 0.08}) {
            Opt o; o.nf = nf; o.K = K; o.sf = sf; o.pen = pen; char nm[96]; snprintf(nm, 96, "nf%d K%d sf%.1f pen%.2f", nf, K, sf, pen); run(nm, o); }
    }
}
