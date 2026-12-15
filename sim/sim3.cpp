// sim3: unequal costs. General per-lane scheduler (lanes refilled one by one, 10-uop kernel) versus aligned
// generations (each thread holds <= G groups whose lanes share one round counter, plus up to 3 free scalar lanes).
#include <bits/stdc++.h>
using namespace std;
using u32 = uint32_t; using u64 = uint64_t;
struct G { u32 n; vector<u32> oo, ot, io, ifr, cost; };
static G build(u32 n, vector<pair<u32,u32>> &E, vector<u32> c) {
    G g; g.n = n; g.cost = c; g.oo.assign(n + 1, 0); g.io.assign(n + 1, 0);
    for (auto [a, b] : E) { g.oo[a + 1]++; g.io[b + 1]++; }
    for (u32 i = 0; i < n; ++i) { g.oo[i + 1] += g.oo[i]; g.io[i + 1] += g.io[i]; }
    g.ot.resize(E.size()); g.ifr.resize(E.size()); auto oc = g.oo, ic = g.io;
    for (auto [a, b] : E) { g.ot[oc[a]++] = b; g.ifr[ic[b]++] = a; }
    return g;
}
static G gen_rlev(u32 n, u32 L, u32 D, double p, u64 seed, double clo, double chi, int dist) {
    mt19937_64 rng(seed); vector<u32> lev(n); for (auto &x : lev) x = rng() % L; sort(lev.begin(), lev.end());
    vector<u32> st(L + 1, 0); for (u32 v = 0; v < n; ++v) st[lev[v] + 1]++; for (u32 l = 0; l < L; ++l) st[l + 1] += st[l];
    vector<pair<u32,u32>> E;
    for (u32 v = 0; v < n; ++v) { if (lev[v] + 1 >= L) continue; set<u32> s; int tr = 0;
        while (s.size() < D && tr++ < 100) { u32 sp = 1; while ((rng() % 1000000) / 1e6 > p && lev[v] + sp + 1 < L) ++sp; u32 l2 = min(L - 1, lev[v] + sp);
            if (st[l2 + 1] == st[l2]) continue; s.insert(st[l2] + rng() % (st[l2 + 1] - st[l2])); }
        for (u32 x : s) E.push_back({v, x}); }
    vector<u32> c(n);
    for (auto &x : c) { double u = (rng() >> 11) * 0x1.0p-53; x = dist == 0 ? (u32)exp(log(clo) + (log(chi) - log(clo)) * u) : (u32)(clo + (chi - clo) * u);
        if (dist == 2) { double w = (rng() >> 11) * 0x1.0p-53; x = w < 0.55 ? (u32)clo : (u32)(clo + (chi - clo) * u); } }
    // scale to total 2^36
    double tot = 0; for (auto x : c) tot += x; double f = 68719476736.0 / tot; if (dist != 2) for (auto &x : c) x = max<u32>(1, (u32)(x * f));
    return build(n, E, c);
}
static G gen_win(u32 n, u32 Wn, u32 D, u64 seed, double clo, double chi, double frac) {
    mt19937_64 rng(seed); vector<pair<u32,u32>> E;
    for (u32 v = 0; v < n; ++v) { set<u32> s; u32 d = rng() % (2 * D + 1); for (u32 t = 0; t < d && v + 1 < n; ++t) { u32 w = v + 1 + rng() % Wn; if (w < n) s.insert(w); } for (u32 x : s) E.push_back({v, x}); }
    vector<u32> c(n); for (auto &x : c) { double u = (rng() >> 11) * 0x1.0p-53, w = (rng() >> 11) * 0x1.0p-53; x = w < frac ? (u32)clo : (u32)(clo + (chi - clo) * u); }
    { double tot = 0; for (auto x : c) tot += x; double f = 68719476736.0 / tot; for (auto &x : c) x = max<u32>(1, (u32)(x * f)); }
    return build(n, E, c);
}
static G gen_t6(u64 seed, double hf) {
    mt19937_64 rng(seed); u32 L = 64, W = 1024, n = L * W; vector<pair<u32,u32>> E;
    auto U = [&]() { return (rng() >> 11) * 0x1.0p-53; };
    for (u32 l = 0; l + 1 < L; ++l) for (u32 i = 0; i < W; ++i) { set<u32> s; while (s.size() < 6) s.insert((l + 1) * W + rng() % W); for (u32 x : s) E.push_back({l * W + i, x}); }
    vector<u32> c(n); normal_distribution<double> N(0, 1);
    for (auto &x : c) x = U() < hf ? (u32)exp(log(1e6) + (log(9.4e6) - log(1e6)) * U()) : (u32)exp(log(0.55e6) + 0.5 * N(rng));
    { double tot = 0; for (auto x : c) tot += x; double f = 68719476736.0 / tot; for (auto &x : c) x = max<u32>(1, (u32)(x * f)); }
    vector<u32> sc = c; sort(sc.begin(), sc.end()); printf("t6 q10 %.0f q50 %.0f max %.0f%c", (double)sc[n / 10], (double)sc[n / 2], (double)sc.back(), 10);
    return build(n, E, c);
}
static vector<u64> tail_of(const G &g, u64 &cp) { vector<u64> t(g.n); cp = 0;
    for (u32 v = 0; v < g.n; ++v) { u64 b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, t[g.ifr[e]]); t[v] = b + g.cost[v]; cp = max(cp, t[v]); } return t; }
static double step_al(int k) {
    if (k <= 0) return 0;
    static const double X[] = {1, 4, 8, 12, 16, 19, 27, 35, 40}, Y[] = {2.6, 2.75, 3.0, 3.35, 3.9, 4.4, 6.09, 7.75, 8.9};
    for (int i = 0; i + 1 < 9; ++i) if (k <= X[i + 1]) return Y[i] + (Y[i + 1] - Y[i]) * (k - X[i]) / (X[i + 1] - X[i]);
    return 0.2215 * k;
}
static double step_gen(int k) { return k <= 12 ? step_al(k) * 1.03 : step_al(k) * 1.075; } // per-lane b: 10 uops / vector
static vector<double> SPD;
// mode 0: general (cap K lanes, refill one by one). mode 1: aligned generations.
struct Res { double t; double occ; double groups; };
static int LW = 0;
static Res simulate(const G &g, int T, int mode, int K, int Gmax, int thr, int scal, bool srt = false) {
    u64 cp; auto tl = tail_of(g, cp);
    vector<u32> pend(g.n);
    struct HP { set<pair<u64,u32>> bt; set<pair<u32,u32>> bc; const G *g; const vector<u64> *tl;
        bool empty() const { return bt.empty(); }
        void push(pair<u64,u32> p) { bt.insert(p); bc.insert({g->cost[p.second], p.second}); }
        pair<u64,u32> top() const { return *bt.rbegin(); }
        void pop() { auto p = *bt.rbegin(); bt.erase(p); bc.erase({g->cost[p.second], p.second}); }
        void erase(u32 v) { bt.erase({(*tl)[v], v}); bc.erase({g->cost[v], v}); }
        // nearest-cost ready vertex to c (log distance)
        int nearest(u32 c) const { if (bc.empty()) return -1; auto it = bc.lower_bound({c, 0}); int best = -1; double bd = 1e300;
            if (it != bc.end()) { bd = log((double)it->first / c); best = it->second; }
            if (it != bc.begin()) { auto jt = prev(it); double d = log((double)c / jt->first); if (d < bd) { bd = d; best = jt->second; } }
            return best; } } hp; hp.g = &g; hp.tl = &tl;
    for (u32 v = 0; v < g.n; ++v) { pend[v] = g.oo[v + 1] - g.oo[v]; if (!pend[v]) hp.push({tl[v], v}); }
    struct Grp { vector<pair<u32,double>> l; }; // vertex, remaining rounds
    struct Th { vector<Grp> gr; vector<pair<u32,double>> sc; int k() const { int s = sc.size(); for (auto &x : gr) s += x.l.size(); return s; } };
    vector<Th> th(T);
    double t = 0, occA = 0, grA = 0; u32 done = 0;
    auto rate = [&](int i) { int k = th[i].k(); if (!k) return 0.0; if (LW && i == 0) return 1e9 / 2.5 * SPD[i]; return 1e9 / (mode == 0 ? step_gen(k) : step_al(k)) * SPD[i]; };
    auto fill = [&](int i) {
        Th &h = th[i];
        if (LW && i == 1) return;
        if (LW && i == 0) { if (h.sc.empty() && !hp.empty()) { auto v = hp.top().second; hp.pop(); h.sc.push_back({v, (double)g.cost[v]}); } return; }
        if (mode == 0) { while (h.k() < K && !hp.empty()) { auto v = hp.top().second; hp.pop(); if (h.gr.empty()) h.gr.push_back({}); h.gr[0].l.push_back({v, (double)g.cost[v]}); } return; }
        // stragglers to scalar slots
        for (size_t q = 0; q < h.gr.size();) { if ((int)(h.gr[q].l.size() + h.sc.size()) <= scal) { for (auto &x : h.gr[q].l) h.sc.push_back(x); h.gr.erase(h.gr.begin() + q); } else ++q; }
        while ((int)h.sc.size() < scal && !h.gr.empty() == false && false) {}
        // new group when room
        if ((int)h.gr.size() < Gmax && h.k() <= thr && !hp.empty()) {
            Grp ng; int room = K - h.k();
            if (!srt) { while ((int)ng.l.size() < room && !hp.empty()) { auto v = hp.top().second; hp.pop(); ng.l.push_back({v, (double)g.cost[v]}); } }
            else { auto a = hp.top().second; hp.pop(); ng.l.push_back({a, (double)g.cost[a]});
                while ((int)ng.l.size() < room && !hp.empty()) { int v = hp.nearest(g.cost[a]); hp.erase(v); ng.l.push_back({(u32)v, (double)g.cost[v]}); } }
            h.gr.push_back(ng);
        }
        // empty scalar slots take single vertices
        while ((int)h.sc.size() < scal && h.k() < K && !hp.empty()) { auto v = hp.top().second; hp.pop(); h.sc.push_back({v, (double)g.cost[v]}); }
    };
    for (int i = 0; i < T; ++i) fill(i);
    while (done < g.n) {
        double dt = 1e300;
        for (int i = 0; i < T; ++i) { double r = rate(i); if (r == 0) continue;
            for (auto &gr : th[i].gr) for (auto &x : gr.l) dt = min(dt, x.second / r);
            for (auto &x : th[i].sc) dt = min(dt, x.second / r); }
        if (dt == 1e300) { fprintf(stderr, "stuck\n"); exit(1); }
        t += dt;
        double occ = 0; int ng = 0;
        for (int i = 0; i < T; ++i) { occ += th[i].k(); ng += th[i].gr.size(); }
        occA += occ * dt; grA += ng * dt;
        for (int i = 0; i < T; ++i) { double r = rate(i); if (r == 0) continue;
            auto adv = [&](vector<pair<u32,double>> &L) { for (size_t q = 0; q < L.size();) { L[q].second -= dt * r; if (L[q].second <= 1e-6) { u32 v = L[q].first; ++done;
                for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) { u32 u = g.ifr[e]; if (--pend[u] == 0) hp.push({tl[u], u}); } L[q] = L.back(); L.pop_back(); } else ++q; } };
            for (auto &gr : th[i].gr) adv(gr.l);
            adv(th[i].sc);
            for (size_t q = 0; q < th[i].gr.size();) { if (th[i].gr[q].l.empty()) th[i].gr.erase(th[i].gr.begin() + q); else ++q; } }
        for (int i = 0; i < T; ++i) fill(i);
    }
    return {t, occA / t / T, grA / t / T};
}
int main(int argc, char **argv) {
    SPD.assign(12, 1.0); for (int i = 0; i < 12; ++i) SPD[i] = 1.0 + 0.08 * (0.5 - (i / 2) / 5.0);
    struct Cfg { const char *nm; u32 L, D; double p, clo, chi; int dist; };
    vector<Cfg> cs = {{"t9 logu 0.5-1.9", 34, 7, 0.6, 0.5e6, 1.9e6, 0}, {"t9 uni 0.2-1.9", 34, 7, 0.6, 0.2e6, 1.9e6, 1},
                      {"t8 half 2^19", 165, 6, 0.6, 524288, 3.6e6, 2}, {"t8 half p.85", 165, 6, 0.85, 524288, 3.6e6, 2}};
    vector<pair<string,G>> gs;
    for (auto &c : cs) if (c.dist == 99) gs.push_back({c.nm, gen_rlev(65536, c.L, c.D, c.p, 7, c.clo, c.chi, c.dist)});
    for (double hf : {0.1, 0.05}) { char nm[64]; snprintf(nm, 64, "t6 hf%.2f", hf); gs.push_back({nm, gen_t6(7, hf)}); }
    for (auto &[nm0, g] : gs) { const char *nm = nm0.c_str(); struct { const char *nm; } c{nm};
        u64 cp; tail_of(g, cp); { vector<u32> lv(g.n); u32 L = 0; for (u32 v = 0; v < g.n; ++v) { u32 b = 0; for (u32 e = g.io[v]; e < g.io[v + 1]; ++e) b = max(b, lv[g.ifr[e]]); lv[v] = b + 1; L = max(L, lv[v]); }
            double tot = 0; for (auto x : g.cost) tot += x; printf("depth %u tot 2^%.2f%c", L, log2(tot), 10); }
        printf("%-17s ratio %.0f lb_al %.3f lb_gen %.3f\n", c.nm, 68719476736.0 / cp, 68719476736.0 * 0.01846e-9, 68719476736.0 * 0.0199e-9);
        for (int lw : {0, 1}) { LW = lw;
        auto r0 = simulate(g, 12, 0, 27, 1, 0, 0);
        printf("   general K27          %.3f occ %.1f\n", r0.t, r0.occ);
        printf("   LW %d%c", lw, 10);
        for (int srt : {1}) for (int sc : {3}) for (int Gm : {1, 2}) for (int thr : {20}) {
            auto r = simulate(g, 12, 1, 35, Gm, thr, sc, srt);
            printf("   agen srt%d sc%d G%d thr%-2d %.3f occ %.1f groups %.2f%c", srt, sc, Gm, thr, r.t, r.occ, r.groups, 10);
        } }
        fflush(stdout);
    }
}
