// gen kind log2total : 61 = test-6-like (log-uniform 14 oct), 9 = layered 34 x 1928 uniform (cohort path)
#include <bits/stdc++.h>
int main(int argc, char **argv) {
    int kind = atoi(argv[1]); double total = std::exp2(atof(argv[2]));
    std::mt19937_64 rng(4242); auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
    std::vector<std::pair<uint32_t, uint32_t>> E; std::vector<double> c; uint32_t L, W, D;
    if (kind == 61) { L = 64; W = 1024; D = 6; } else { L = 34; W = 1928; D = 7; }
    uint32_t n = L * W;
    for (uint32_t l = 0; l + 1 < L; ++l) for (uint32_t i = 0; i < W; ++i) { std::set<uint32_t> s; while (s.size() < D) s.insert((l + 1) * W + rng() % W); for (auto t : s) E.push_back({l * W + i, t}); }
    for (uint32_t v = 0; v < n; ++v) c.push_back(kind == 61 ? std::exp2(14.0 * U()) : 0.2 + 1.7 * U());
    double tot = 0; for (double x : c) tot += x;
    printf("%u %zu\n", n, E.size());
    for (uint32_t v = 0; v < n; ++v) printf("%llu %u\n", (unsigned long long)(rng() >> 1), (uint32_t)std::max(1.0, c[v] * total / tot));
    for (auto [a, b] : E) printf("%u %u\n", a + 1, b + 1);
}
