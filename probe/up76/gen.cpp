// synthetic judge-like graphs (same generator as up75 make_fd), total scaled by argv[2]
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <string>
int main(int argc, char **argv) {
  int kind = atoi(argv[1]); double scale = argc > 2 ? atof(argv[2]) : 1.0;
  std::mt19937_64 rng(4242);
  auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
  std::vector<std::pair<std::uint32_t, std::uint32_t>> E; std::vector<double> c; std::uint32_t n; double total;
  if (kind == 123 || kind == 124) {
    const std::uint32_t L = 256, W = 64; n = L * W; total = 8589934592.0;
    for (std::uint32_t l = 0; l + 1 < L; ++l) for (std::uint32_t i = 0; i < W; ++i) { const std::uint32_t a = (std::uint32_t)(rng() % W); E.push_back(kind == 123 ? std::make_pair(l * W + a, (l + 1) * W + i) : std::make_pair(l * W + i, (l + 1) * W + a)); }
    std::vector<double> lc(L); for (auto &x : lc) x = std::exp2(24.0 * U());
    for (std::uint32_t v = 0; v < n; ++v) c.push_back(lc[v / W]);
  } else if (kind == 121 || kind == 122) {
    const std::uint32_t L = 256, W = 64; n = L * W; total = 8589934592.0;
    for (std::uint32_t l = 0; l + 1 < L; ++l) for (std::uint32_t i = 0; i < W; ++i) E.push_back({l * W + (kind == 121 ? i : (std::uint32_t)(rng() % W)), (l + 1) * W + i});
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> lc(L); for (auto &x : lc) x = std::exp(nd(rng));
    for (std::uint32_t v = 0; v < n; ++v) c.push_back(lc[v / W]);
  } else if (kind == 10) {
    const std::uint32_t L = 1024, W = 64, D = 3; n = L * W; total = 68719476736.0;
    for (std::uint32_t l = 0; l + 1 < L; ++l) for (std::uint32_t i = 0; i < W; ++i) {
      std::uint32_t picks[3]; std::uint32_t np = 0;
      while (np < D) { std::uint32_t v = (l + 1) * W + (std::uint32_t)(rng() % W); bool dup = false; for (std::uint32_t q = 0; q < np; ++q) dup |= picks[q] == v; if (!dup) picks[np++] = v; }
      for (std::uint32_t q = 0; q < np; ++q) E.push_back({l * W + i, picks[q]});
    }
    for (std::uint32_t v = 0; v < n; ++v) c.push_back(std::exp2(2.0 * U()));
  } else {
    const std::uint32_t L = 256, W = 32; n = L * W; total = 17179869184.0;
    for (std::uint32_t l = 0; l + 1 < L; ++l) for (std::uint32_t i = 0; i < W; ++i) {
      if (kind == 111) E.push_back({l * W + i, (l + 1) * W + i});
      else if (kind == 112) E.push_back({l * W + (std::uint32_t)(rng() % W), (l + 1) * W + i});
      else E.push_back({l * W + i, (l + 1) * W + (std::uint32_t)(rng() % W)});
    }
    for (std::uint32_t v = 0; v < n; ++v) c.push_back(1.0);
  }
  std::sort(E.begin(), E.end());
  double tot = 0; for (double x : c) tot += x;
  const double f = total * scale / tot;
  printf("%u %zu\n", n, E.size());
  for (std::uint32_t v = 0; v < n; ++v) printf("%llu %u\n", (unsigned long long)(rng() >> 1), (std::uint32_t)std::max(1.0, c[v] * f));
  for (auto [a, b] : E) printf("%u %u\n", a + 1, b + 1);
}
