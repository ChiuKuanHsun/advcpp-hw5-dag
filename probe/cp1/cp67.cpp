// critical path + parallelism profile of up79 t6/t7-like graphs
#include <bits/stdc++.h>
int main() {
  struct Tc { const char *nm; int L, W, D; double oct; };
  const Tc ts[] = {{"t7", 64, 1024, 6, 24}, {"t6", 64, 1024, 6, 13}, {"t7b", 64, 1024, 10, 24}};
  for (const Tc &t : ts) {
    std::mt19937_64 rng(7 + t.L + t.D);
    auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
    std::uint32_t n = t.L * t.W; std::vector<std::pair<std::uint32_t, std::uint32_t>> E;
    for (int l = 0; l + 1 < t.L; ++l) for (int i = 0; i < t.W; ++i) {
      std::uint32_t p[16]; int np = 0;
      while (np < t.D) { std::uint32_t v = (l + 1) * t.W + rng() % t.W; bool d = false; for (int q = 0; q < np; ++q) d |= p[q] == v; if (!d) p[np++] = v; }
      for (int q = 0; q < np; ++q) E.push_back({(std::uint32_t)(l * t.W + i), p[q]});
    }
    std::sort(E.begin(), E.end());
    std::vector<double> c(n); double tot = 0; for (auto &x : c) { x = std::exp2(t.oct * U()); tot += x; }
    std::vector<std::uint64_t> cost(n); for (std::uint32_t v = 0; v < n; ++v) cost[v] = (std::uint64_t)std::max(1.0, c[v] * 68719476736.0 / tot);
    std::vector<std::vector<std::uint32_t>> par(n); for (auto [a, b] : E) par[b].push_back(a);
    std::vector<std::uint64_t> fin(n), st(n); std::uint64_t cp = 0, mx = 0;
    for (std::uint32_t v = 0; v < n; ++v) { std::uint64_t s = 0; for (auto p : par[v]) s = std::max(s, fin[p]); st[v] = s; fin[v] = s + cost[v]; cp = std::max(cp, fin[v]); mx = std::max(mx, cost[v]); }
    // ASAP profile: work available per time decile if every vertex ran at latency speed
    std::vector<double> prof(20, 0);
    for (std::uint32_t v = 0; v < n; ++v) for (int b = 0; b < 20; ++b) { double lo = cp * b / 20.0, hi = cp * (b + 1) / 20.0; double a = std::max<double>(lo, st[v]), e = std::min<double>(hi, fin[v]); if (e > a) prof[b] += (e - a) / (hi - lo); }
    printf("%s: cp %.3g rounds (%.0f ms @2.5ns), max vertex %.3g, total/cp %.1f; ASAP lanes per 5%%:", t.nm, (double)cp, cp * 2.5e-6, (double)mx, 68719476736.0 / cp);
    for (double x : prof) printf(" %.0f", x); printf("\n");
  }
}
