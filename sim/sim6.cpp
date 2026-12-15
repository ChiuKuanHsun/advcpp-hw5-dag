// sim4: fast workers (FW) + throughput workers (general per-lane kernel or aligned cohorts) on test-6-like graphs.
// FW threads hold <= KF lanes at a short step; when an FW lane is free it takes the most critical work among the
// ready pool top and the lanes running on throughput threads (migration keeps the lane's progress).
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
static double step_al(int k) {
    if (k <= 0) return 0;
    static const double X[] = {1, 4, 8, 12, 16, 19, 27, 35, 40}, Y[] = {2.6, 2.75, 3.0, 3.35, 3.9, 4.4, 6.09, 7.75, 8.9};
    for (int i = 0; i + 1 < 9; ++i) if (k <= X[i + 1]) return Y[i] + (Y[i + 1] - Y[i]) * (k - X[i]) / (X[i + 1] - X[i]);
    return 0.2215 * k;
}
static double step_gen(int k) { return k <= 12 ? step_al(k) * 1.03 : step_al(k) * 1.075; }
static double step_s2v4_18() { return 4.71; }
struct Opt { int F = 2, KF = 10; int mode = 0; int K = 18; double gstep = 0; int Gmax = 1, thr = 20, scal = 3; bool pull = true; double fwstep = 3.09; double sibpen = 0.96; bool ded = false; bool pr = false; int KS = 2; double sstep = 2.63; };
struct Res { double t; double fwfrac; };
static Res simulate(const G &g, const Opt &o) {
    const int T = 12;
    vector<double> tl(g.n); for (u32 v = 0; v < g.n; ++v) { double b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, tl[g.ifr[e]]); tl[v] = b + g.cost[v]; }
    vector<double> SPD(T); for (int i = 0; i < T; ++i) SPD[i] = 1.0 + 0.08 * (0.5 - (i % 6) / 5.0);
    for (int i = 0; i < T; ++i) if (i >= 6 && i - 6 < o.F) SPD[i] *= (o.ded || o.pr) ? 1.0 : o.sibpen; // SMT sibling of a fast worker
    vector<u32> pend(g.n);
    set<pair<double,u32>> bt; set<pair<double,u32>> bc; // ready pool by tail / by cost
    auto push = [&](u32 v) { bt.insert({tl[v], v}); bc.insert({g.cost[v], v}); };
    auto erase = [&](u32 v) { bt.erase({tl[v], v}); bc.erase({g.cost[v], v}); };
    auto nearest = [&](double c) -> int { if (bc.empty()) return -1; auto it = bc.lower_bound({c, 0}); int best = -1; double bd = 1e300;
        if (it != bc.end()) { bd = log(it->first / c); best = it->second; }
        if (it != bc.begin()) { auto jt = prev(it); double d = log(c / jt->first); if (d < bd) { bd = d; best = jt->second; } } return best; };
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) push(v); }
    struct Ln { u32 v; double rem; };
    struct Th { vector<vector<Ln>> gr; vector<Ln> sc; int k() const { int s = sc.size(); for (auto &x : gr) s += x.size(); return s; } };
    vector<Th> th(T);
    auto isfw = [&](int i) { return i < o.F || (o.pr && i >= 6 && i - 6 < o.F); };
    auto issib = [&](int i) { return o.pr && i >= 6 && i - 6 < o.F; };
    auto isoff = [&](int i) { return o.ded && i >= 6 && i - 6 < o.F; };
    auto rate = [&](int i) {
        int k = th[i].k(); if (!k || isoff(i)) return 0.0;
        double st = issib(i) ? o.sstep : isfw(i) ? (o.pr ? o.fwstep : o.ded ? (k <= 8 ? 2.61 : 2.62) : k <= 1 ? 2.7 : k <= 4 ? 2.8 : o.fwstep) : o.mode == 0 ? (o.gstep > 0 ? o.gstep : step_gen(k)) : step_al(k);
        if (!isfw(i) && o.mode == 0 && o.gstep > 0) st = o.gstep * min(1.0, 0.45 + 0.55 * k / o.K); // fewer lanes -> shorter step
        return 1e9 / st * SPD[i]; };
    double t = 0, fwwork = 0; u32 done = 0;
    auto fill = [&](int i) {
        Th &h = th[i];
        if (isoff(i)) return;
        if (isfw(i)) {
            while (h.k() < (issib(i) ? o.KS : o.KF)) {
                // most critical: pool top vs running throughput lanes (remaining tail = tail - done rounds)
                double best = bt.empty() ? -1 : bt.rbegin()->first; int bi = -1, bg = -1, bl = -1;
                if (o.pull) for (int j = o.F; j < T; ++j) { if (isfw(j)) continue;
                    for (int q = 0; q < (int)th[j].gr.size(); ++q) for (int l = 0; l < (int)th[j].gr[q].size(); ++l) { auto &x = th[j].gr[q][l]; double r = tl[x.v] - (g.cost[x.v] - x.rem); if (r > best) { best = r; bi = j; bg = q; bl = l; } }
                    for (int l = 0; l < (int)th[j].sc.size(); ++l) { auto &x = th[j].sc[l]; double r = tl[x.v] - (g.cost[x.v] - x.rem); if (r > best) { best = r; bi = j; bg = -2; bl = l; } }
                }
                if (bi >= 0) { auto &Lv = bg == -2 ? th[bi].sc : th[bi].gr[bg]; h.sc.push_back(Lv[bl]); Lv[bl] = Lv.back(); Lv.pop_back();
                    if (bg >= 0 && th[bi].gr[bg].empty()) th[bi].gr.erase(th[bi].gr.begin() + bg); continue; }
                if (bt.empty()) break;
                u32 v = bt.rbegin()->second; erase(v); h.sc.push_back({v, g.cost[v]});
            }
            return;
        }
        if (o.mode == 0) { if (h.gr.empty()) h.gr.push_back({}); while (h.k() < o.K && !bt.empty()) { u32 v = bt.rbegin()->second; erase(v); h.gr[0].push_back({v, g.cost[v]}); } return; }
        for (size_t q = 0; q < h.gr.size();) { if ((int)(h.gr[q].size() + h.sc.size()) <= o.scal) { for (auto &x : h.gr[q]) h.sc.push_back(x); h.gr.erase(h.gr.begin() + q); } else ++q; }
        if ((int)h.gr.size() < o.Gmax && h.k() <= o.thr && !bt.empty()) {
            vector<Ln> ng; int room = o.K - h.k();
            u32 a = bt.rbegin()->second; erase(a); ng.push_back({a, g.cost[a]});
            while ((int)ng.size() < room && !bt.empty()) { int v = nearest(g.cost[a]); erase(v); ng.push_back({(u32)v, g.cost[v]}); }
            h.gr.push_back(ng);
        }
        while ((int)h.sc.size() < o.scal && h.k() < o.K && !bt.empty()) { u32 v = bt.rbegin()->second; erase(v); h.sc.push_back({v, g.cost[v]}); }
    };
    auto fillall = [&]() { for (int i = 0; i < T; ++i) if (isfw(i)) fill(i); for (int i = 0; i < T; ++i) if (!isfw(i)) fill(i); for (int i = 0; i < T; ++i) if (isfw(i)) fill(i); };
    fillall();
    while (done < g.n) {
        double dt = 1e300;
        for (int i = 0; i < T; ++i) { double r = rate(i); if (r == 0) continue;
            for (auto &gr : th[i].gr) for (auto &x : gr) dt = min(dt, x.rem / r);
            for (auto &x : th[i].sc) dt = min(dt, x.rem / r); }
        if (dt == 1e300) { fprintf(stderr, "stuck\n"); exit(1); }
        t += dt;
        for (int i = 0; i < T; ++i) { double r = rate(i); if (r == 0) continue;
            if (isfw(i)) fwwork += dt * r * th[i].k();
            auto adv = [&](vector<Ln> &L) { for (size_t q = 0; q < L.size();) { L[q].rem -= dt * r; if (L[q].rem <= 1e-6) { u32 v = L[q].v; ++done;
                for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) push(u); } L[q] = L.back(); L.pop_back(); } else ++q; } };
            for (auto &gr : th[i].gr) adv(gr);
            adv(th[i].sc);
            for (size_t q = 0; q < th[i].gr.size();) { if (th[i].gr[q].empty()) th[i].gr.erase(th[i].gr.begin() + q); else ++q; } }
        fillall();
    }
    return {t, fwwork / 68719476736.0};
}
int main(int argc, char **argv) {
    for (int kind : {0}) {
        G g = gen6(kind, 4242);
        double cp = 0; { vector<double> tl(g.n); for (u32 v = 0; v < g.n; ++v) { double b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, tl[g.ifr[e]]); tl[v] = b + g.cost[v]; cp = max(cp, tl[v]); } }
        printf("%s ratio %.0f\n", kind ? "t6q" : "t6k", 68719476736.0 / cp);
        auto run = [&](const char *nm, Opt o) { auto r = simulate(g, o); printf("  %-28s %.3f  fw %.1f%%\n", nm, r.t, 100 * r.fwfrac); fflush(stdout); };
        { Opt o; o.F = 2; o.mode = 0; o.K = 18; o.gstep = 4.71; run("gen S2V4 FW2", o); }
        { Opt o; o.F = 3; o.mode = 0; o.K = 18; o.gstep = 4.71; run("gen S2V4 FW3", o); }
        for (int F : {1, 2, 3, 4}) { Opt o; o.F = F; o.KF = 8; o.fwstep = 2.72; o.pr = true; o.KS = 2; o.sstep = 2.63; o.mode = 0; o.K = 18; o.gstep = 4.71; char nm[64]; snprintf(nm, 64, "gen S2V4 pairFW%d Y2|S2", F); run(nm, o); }
        for (int F : {2, 3}) { Opt o; o.F = F; o.KF = 4; o.fwstep = 2.55; o.pr = true; o.KS = 2; o.sstep = 2.56; o.mode = 0; o.K = 18; o.gstep = 4.71; char nm[64]; snprintf(nm, 64, "gen S2V4 pairFW%d Y1|S2", F); run(nm, o); }
    }
}
