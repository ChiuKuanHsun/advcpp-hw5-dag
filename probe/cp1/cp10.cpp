// critical path (rounds) of the up76 kind-10 synthetic graph (test-10-like)
#include <bits/stdc++.h>
int main() {
  std::mt19937_64 rng(4242);
  auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
  const std::uint32_t L = 1024, W = 64, D = 3; const std::uint32_t n = L * W; const double total = 68719476736.0;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> E; std::vector<double> c;
  for (std::uint32_t l = 0; l + 1 < L; ++l) for (std::uint32_t i = 0; i < W; ++i) {
    std::uint32_t picks[3]; std::uint32_t np = 0;
    while (np < D) { std::uint32_t v = (l + 1) * W + (std::uint32_t)(rng() % W); bool dup = false; for (std::uint32_t q = 0; q < np; ++q) dup |= picks[q] == v; if (!dup) picks[np++] = v; }
    for (std::uint32_t q = 0; q < np; ++q) E.push_back({l * W + i, picks[q]});
  }
  for (std::uint32_t v = 0; v < n; ++v) c.push_back(std::exp2(2.0 * U()));
  double tot = 0; for (double x : c) tot += x; const double f = total / tot;
  std::vector<std::uint64_t> cost(n); for (std::uint32_t v = 0; v < n; ++v) cost[v] = (std::uint64_t)std::max(1.0, c[v] * f);
  std::sort(E.begin(), E.end());
  std::vector<std::uint64_t> fin(n, 0), st(n, 0);
  std::vector<std::vector<std::uint32_t>> par(n); for (auto [a, b] : E) par[b].push_back(a);
  std::uint64_t cp = 0;
  for (std::uint32_t v = 0; v < n; ++v) { std::uint64_t s = 0; for (auto p : par[v]) s = std::max(s, fin[p]); st[v] = s; fin[v] = s + cost[v]; cp = std::max(cp, fin[v]); }
  // slack histogram: how many vertices are within x% of critical
  std::vector<std::uint64_t> tail(n, 0); // longest path from v start to end incl v
  std::vector<std::vector<std::uint32_t>> ch(n); for (auto [a, b] : E) ch[a].push_back(b);
  for (std::int64_t v = n - 1; v >= 0; --v) { std::uint64_t t = 0; for (auto q : ch[v]) t = std::max(t, tail[q]); tail[v] = t + cost[v]; }
  int k1 = 0, k3 = 0, k5 = 0; for (std::uint32_t v = 0; v < n; ++v) { double sl = (double)(st[v] + tail[v]) / cp; k1 += sl > 0.99; k3 += sl > 0.97; k5 += sl > 0.95; }
  printf("cp %llu rounds; total/cp %.1f; at 4.137 s -> %.4f ns/round; near-critical >99%% %d >97%% %d >95%% %d\n", (unsigned long long)cp, total / cp, 4.137e9 / cp, k1, k3, k5);
}
