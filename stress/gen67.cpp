// gen67 L W D OCT: up79-style layered graph (t7: 64 1024 6 24, t6: 64 1024 6 13, t7b: 64 1024 10 24), total 2^36
#include <bits/stdc++.h>
int main(int argc, char **argv) {
  int L = atoi(argv[1]), W = atoi(argv[2]), D = atoi(argv[3]); double oct = atof(argv[4]), total = 68719476736.0;
  std::mt19937_64 rng(7 + L + D);
  auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
  std::uint32_t n = L * W; std::vector<std::pair<std::uint32_t, std::uint32_t>> E;
  for (int l = 0; l + 1 < L; ++l) for (int i = 0; i < W; ++i) {
    std::uint32_t p[16]; int np = 0;
    while (np < D) { std::uint32_t v = (l + 1) * W + rng() % W; bool d = false; for (int q = 0; q < np; ++q) d |= p[q] == v; if (!d) p[np++] = v; }
    for (int q = 0; q < np; ++q) E.push_back({(std::uint32_t)(l * W + i), p[q]});
  }
  std::sort(E.begin(), E.end());
  std::vector<double> c(n); double tot = 0; for (auto &x : c) { x = std::exp2(oct * U()); tot += x; }
  printf("%u %zu\n", n, E.size());
  for (std::uint32_t v = 0; v < n; ++v) printf("%llu %u\n", (unsigned long long)(rng() >> 1), (unsigned)std::max(1.0, c[v] * total / tot));
  for (auto [a, b] : E) printf("%u %u\n", a + 1, b + 1);
}
