// Offline analysis of the test-7-like synthetic (layered_var 64x1024, out-degree U[0,20], 24-octave costs).
// Model: infinite lanes; vertex speed = fast ns/round if in the near-critical set S, else slow ns/round.
#include <bits/stdc++.h>
struct G { std::uint32_t n; std::vector<std::uint32_t> cost, out_off, out_to, in_off, in_from; };
static G layered_var(std::uint32_t L, std::uint32_t W, std::uint32_t D, double k, double total, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uint32_t n = L * W;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> E;
    for (std::uint32_t l = 0; l + 1 < L; ++l)
        for (std::uint32_t i = 0; i < W; ++i) {
            std::uint32_t u = l * W + i;
            std::uint32_t d = rng() % (2 * D + 1);
            std::uint32_t picks[64]; std::uint32_t np = 0;
            while (np < d) { std::uint32_t v = (l + 1) * W + rng() % W; bool dup = false; for (std::uint32_t q = 0; q < np; ++q) dup |= picks[q] == v; if (!dup) picks[np++] = v; }
            for (std::uint32_t q = 0; q < np; ++q) E.push_back({u, picks[q]});
        }
    std::sort(E.begin(), E.end());
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<double> w(n); double sw = 0;
    for (auto &x : w) { x = k > 0 ? std::exp2(k * U(rng)) : 1.0; sw += x; }
    G g; g.n = n; g.cost.resize(n); g.out_off.assign(n + 1, 0); g.in_off.assign(n + 1, 0);
    for (std::uint32_t v = 0; v < n; ++v) { rng(); g.cost[v] = (std::uint32_t)std::min<double>(w[v] / sw * total, 1e8); }
    g.out_to.resize(E.size()); g.in_from.resize(E.size());
    for (auto [a, b] : E) { ++g.out_off[a + 1]; ++g.in_off[b + 1]; }
    for (std::uint32_t v = 1; v <= n; ++v) { g.out_off[v] += g.out_off[v - 1]; g.in_off[v] += g.in_off[v - 1]; }
    auto oc = g.out_off, ic = g.in_off;
    for (auto [a, b] : E) { g.out_to[oc[a]++] = b; g.in_from[ic[b]++] = a; }
    return g;
}
int main(int argc, char **argv) {
    G g = layered_var(64, 1024, 10, 24, 68719476736.0 / 2, 777);
    const std::uint32_t n = g.n;
    std::vector<double> tail(n), head(n);
    double tot = 0, cp = 0;
    for (std::uint32_t v = 0; v < n; ++v) {
        double b = 0; for (auto e = g.in_off[v]; e < g.in_off[v + 1]; ++e) b = std::max(b, tail[g.in_from[e]]);
        tail[v] = b + g.cost[v]; tot += g.cost[v]; cp = std::max(cp, tail[v]);
    }
    for (std::uint32_t v = n; v-- > 0;) {
        double h = 0; for (auto e = g.out_off[v]; e < g.out_off[v + 1]; ++e) { auto s = g.out_to[e]; h = std::max(h, head[s] + g.cost[s]); }
        head[v] = h;
    }
    std::printf("n %u tot %.3e cp %.3e ratio %.1f  LBtot %.3f s  cp@2.71 %.3f s\n", n, tot, cp, tot / cp, tot * 0.0205e-9, cp * 2.71e-9);
    const double slow = argc > 1 ? std::atof(argv[1]) : 3.5, fast = 2.71;
    for (double th : {1.01, 0.95, 0.9, 0.85, 0.8, 0.77, 0.75, 0.7, 0.65, 0.6}) {
        std::vector<char> S(n);
        double ws = 0; std::uint32_t cnt = 0;
        for (std::uint32_t v = 0; v < n; ++v) if (head[v] + tail[v] >= th * cp) { S[v] = 1; ws += g.cost[v]; ++cnt; }
        // ASAP schedule with per-vertex speed; finish times
        std::vector<double> st(n), fin(n);
        double mk = 0;
        for (std::uint32_t v = n; v-- > 0;) {
            double s0 = 0; for (auto e = g.out_off[v]; e < g.out_off[v + 1]; ++e) s0 = std::max(s0, fin[g.out_to[e]]);
            st[v] = s0; fin[v] = s0 + g.cost[v] * (S[v] ? fast : slow) * 1e-9; mk = std::max(mk, fin[v]);
        }
        // max concurrency of S vertices
        std::vector<std::pair<double, int>> ev;
        for (std::uint32_t v = 0; v < n; ++v) if (S[v]) { ev.push_back({st[v], 1}); ev.push_back({fin[v], -1}); }
        std::sort(ev.begin(), ev.end());
        int c = 0, mc = 0; double area = 0, last = 0;
        for (auto [t, d] : ev) { area += c * (t - last); last = t; c += d; mc = std::max(mc, c); }
        std::printf("th %.2f |S| %6u work %5.1f%%  makespan %.3f s  maxconc %3d  avgconc %.1f\n", th, cnt, 100 * ws / tot, mk, mc, area / mk);
    }
}
