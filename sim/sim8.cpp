// sim8: test-6-like graphs, mixes of thread types (model from judge kb4 / up32 / up33):
//   A  = throughput worker S2V4: <= 18 lanes, step 4.71 * min(1, 0.45 + 0.55 k / 18)            (sim4 calibration)
//   F  = fast worker (v46 FW, S2Y2): <= 10 lanes, step 2.7 / 2.8 / 3.09; its SMT sibling runs at sibpen
//   T  = tiered worker: <= NF fast lanes (ymm r=3 + scalar r=3) at it/3, <= KT filler lanes at it,
//        it = max(fast ? 3 * lat : 0, cv * (ymm rounds) + 0.2), ymm rounds = 3 * ceil(nfast_vec / 4) + ceil(nfill / 4)
// Fast slots (F, T) pull the most critical work: pool top or any running A / filler lane (progress kept).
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
struct Opt { string types; double sibpen = 0.96, fwstep = 3.09; int NFv = 4, NFs = 1, KT = 20; double lat = 2.7, cv = 1.13; double astep = 4.71; };
static double simulate(const G &g, const Opt &o) {
    const int T = 12;
    vector<double> tl(g.n); for (u32 v = 0; v < g.n; ++v) { double b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, tl[g.ifr[e]]); tl[v] = b + g.cost[v]; }
    vector<char> ty(T); for (int i = 0; i < T; ++i) ty[i] = o.types[i];
    vector<double> SPD(T); for (int i = 0; i < T; ++i) SPD[i] = 1.0 + 0.08 * (0.5 - (i % 6) / 5.0);
    for (int i = 0; i < T; ++i) if (ty[i] == 'F' && ty[(i + 6) % 12] != 'F') SPD[(i + 6) % 12] *= o.sibpen;
    vector<u32> pend(g.n);
    set<pair<double,u32>> bt;
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) bt.insert({tl[v], v}); }
    struct Ln { u32 v; double rem; };
    struct Th { vector<Ln> f, s; }; // f: fast slots (F: all lanes, T: fast tier), s: A lanes or T filler
    vector<Th> th(T);
    const int NF = o.NFv + o.NFs;
    auto rtail = [&](const Ln &x) { return tl[x.v] - (g.cost[x.v] - x.rem); };
    // per-lane rates for slot groups
    auto rates = [&](int i, double &rf, double &rs) {
        rf = rs = 0; Th &h = th[i];
        if (ty[i] == 'A') { int k = h.s.size(); if (k) rs = 1e9 / (o.astep * min(1.0, 0.45 + 0.55 * k / 18.0)) * SPD[i]; return; }
        if (ty[i] == 'F') { int k = h.f.size(); if (k) rf = 1e9 / (k <= 1 ? 2.7 : k <= 4 ? 2.8 : o.fwstep) * SPD[i]; return; }
        int nfl = h.f.size(), nfi = h.s.size();
        int fv = max(0, nfl - o.NFs); // lanes in the fast ymm (scalar slot filled first)
        double yr = 3.0 * ((fv + 3) / 4) + (nfi + 3) / 4;
        double it = max(nfl ? 3 * o.lat : 0.0, yr ? o.cv * yr + 0.2 : 0.0);
        if (it <= 0) return;
        if (nfl) rf = 3e9 / it * SPD[i];
        if (nfi) rs = 1e9 / it * SPD[i];
    };
    auto fillall = [&]() {
        // fast slots first: most critical of pool top and running A / filler lanes
        for (int i = 0; i < T; ++i) {
            int cap = ty[i] == 'F' ? 10 : ty[i] == 'T' ? NF : 0;
            while ((int)th[i].f.size() < cap) {
                double best = bt.empty() ? -1 : bt.rbegin()->first; int bj = -1, bl = -1;
                for (int j = 0; j < T; ++j) if (ty[j] != 'F') for (int l = 0; l < (int)th[j].s.size(); ++l) { double r = rtail(th[j].s[l]); if (r > best) { best = r; bj = j; bl = l; } }
                if (bj >= 0) { th[i].f.push_back(th[bj].s[bl]); th[bj].s[bl] = th[bj].s.back(); th[bj].s.pop_back(); continue; }
                if (bt.empty()) break;
                u32 v = bt.rbegin()->second; bt.erase(prev(bt.end())); th[i].f.push_back({v, g.cost[v]});
            }
        }
        // A lanes take the pool top, then T filler
        for (int i = 0; i < T; ++i) if (ty[i] == 'A') while ((int)th[i].s.size() < 18 && !bt.empty()) { u32 v = bt.rbegin()->second; bt.erase(prev(bt.end())); th[i].s.push_back({v, g.cost[v]}); }
        for (int i = 0; i < T; ++i) if (ty[i] == 'T') while ((int)th[i].s.size() < o.KT && !bt.empty()) { u32 v = bt.rbegin()->second; bt.erase(prev(bt.end())); th[i].s.push_back({v, g.cost[v]}); }
    };
    fillall();
    double t = 0; u32 done = 0;
    while (done < g.n) {
        double dt = 1e300;
        for (int i = 0; i < T; ++i) { double rf, rs; rates(i, rf, rs);
            for (auto &x : th[i].s) dt = min(dt, x.rem / rs);
            for (auto &x : th[i].f) dt = min(dt, x.rem / rf); }
        if (dt == 1e300) { fprintf(stderr, "stuck\n"); exit(1); }
        t += dt;
        for (int i = 0; i < T; ++i) { double rf, rs; rates(i, rf, rs);
            auto adv = [&](vector<Ln> &L, double r) { for (size_t q = 0; q < L.size();) { L[q].rem -= dt * r; if (L[q].rem <= 1e-6) { u32 v = L[q].v; ++done;
                for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) bt.insert({tl[u], u}); } L[q] = L.back(); L.pop_back(); } else ++q; } };
            adv(th[i].s, rs); adv(th[i].f, rf); }
        fillall();
    }
    return t;
}
int main() {
    for (int kind : {0, 1}) {
        G g = gen6(kind, 4242);
        printf("%s\n", kind ? "t6q" : "t6k");
        auto run = [&](const char *nm, Opt o) { printf("  %-40s %.3f\n", nm, simulate(g, o)); fflush(stdout); };
        // types string: index i and i+6 are SMT siblings
        { Opt o; o.types = "FFAAAAAAAAAA"; run("baseline 2F (cores 0,1) + 10A", o); }
        { Opt o; o.types = "FFFAAAAAAAAA"; run("3F + 9A", o); }
        { Opt o; o.types = "TTAAAAAAAAAA"; run("2T + 10A", o); }
        { Opt o; o.types = "TTTAAATAAAAA"; run("4T + 8A", o); }
        { Opt o; o.types = "TTTAAATTTAAA"; run("6T + 6A", o); }
        { Opt o; o.types = "TTTTTTTTTTTT"; run("12T", o); }
        { Opt o; o.types = "FFTTAAAAAAAA"; run("2F + 2T + 8A", o); }
        { Opt o; o.types = "FTTAAAAAAAAA"; run("1F + 2T + 9A", o); }
        { Opt o; o.types = "TTTAAATAAAAA"; o.lat = 3.0; run("4T + 8A (lat 3.0)", o); }
        { Opt o; o.types = "TTTAAATAAAAA"; o.cv = 1.25; run("4T + 8A (cv 1.25)", o); }
        { Opt o; o.types = "TTTAAATAAAAA"; o.KT = 12; run("4T + 8A (KT 12)", o); }
        { Opt o; o.types = "TTTAAATAAAAA"; o.NFv = 8; run("4T + 8A (NFv 8)", o); }
    }
}
