// layered judge-like graph: L layers x W, each vertex D random out-edges into the next layer, cost C (or log-uniform O octaves)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
int main(int argc, char **argv) {
  int L = atoi(argv[1]), W = atoi(argv[2]), D = atoi(argv[3]); double C = atof(argv[4]); double O = argc > 5 ? atof(argv[5]) : 0;
  std::mt19937_64 rng(7);
  std::uint32_t n = L * W;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> E;
  for (int l = 0; l + 1 < L; ++l) for (int i = 0; i < W; ++i) {
    std::vector<std::uint32_t> p;
    while ((int)p.size() < D) { std::uint32_t v = (l + 1) * W + rng() % W; if (std::find(p.begin(), p.end(), v) == p.end()) p.push_back(v); }
    for (auto v : p) E.push_back({(std::uint32_t)(l * W + i), v});
  }
  std::sort(E.begin(), E.end());
  printf("%u %zu\n", n, E.size());
  for (std::uint32_t v = 0; v < n; ++v) { double c = O > 0 ? C * std::exp2(O * ((rng() >> 11) * 0x1.0p-53)) : C; printf("%llu %u\n", (unsigned long long)rng(), (unsigned)c); }
  for (auto [a, b] : E) printf("%u %u\n", a + 1, b + 1);
}
