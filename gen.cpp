// Test generator: gen <type> <n> <m> <total_cost> <rng_seed>
// type: 0 random-dense, 1 deep-layered, 2 chain+jumps, 3 layered-wide,
//       4 spine+leaves, 5 star, 6 tiny-cost, 7 few-huge+many-small(random)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_set>
#include <vector>
#include <algorithm>
using u32 = std::uint32_t;
using u64 = std::uint64_t;

int main(int argc, char **argv) {
    if (argc < 6) { std::fprintf(stderr, "usage\n"); return 1; }
    int type = std::atoi(argv[1]);
    u32 n = std::strtoul(argv[2], 0, 10), m = std::strtoul(argv[3], 0, 10);
    double total = std::strtod(argv[4], 0);
    std::mt19937_64 rng(std::strtoull(argv[5], 0, 10));
    auto rnd = [&](u64 lo, u64 hi) { return lo + rng() % (hi - lo + 1); };

    std::unordered_set<u64> seen;
    seen.reserve(m * 2);
    std::vector<std::pair<u32, u32>> edges;
    edges.reserve(m);
    auto add = [&](u32 u, u32 v) { // 1-based, u<v
        if (u == v || edges.size() >= m) return;
        if (u > v) std::swap(u, v);
        if (seen.insert(u64(u) << 32 | v).second) edges.push_back({u, v});
    };

    std::vector<double> w(n + 1, 1.0);
    std::uniform_real_distribution<double> U(0, 1);
    switch (type) {
    case 0:
        while (edges.size() < m) add(rnd(1, n), rnd(1, n));
        for (u32 v = 1; v <= n; ++v) w[v] = U(rng);
        break;
    case 1: { // deep layered: 1000 layers of 200, edges to next 1..3 layers
        u32 L = 1000, W = n / L;
        while (edges.size() < m) {
            u32 l = rnd(0, L - 2), d = rnd(1, 3);
            if (l + d >= L) continue;
            add(l * W + rnd(1, W), (l + d) * W + rnd(1, W));
        }
        for (u32 v = 1; v <= n; ++v) w[v] = U(rng);
        break;
    }
    case 2:
        for (u32 v = 1; v < n; ++v) add(v, v + 1);
        while (edges.size() < m) add(rnd(1, n), rnd(1, n));
        for (u32 v = 1; v <= n; ++v) w[v] = U(rng);
        break;
    case 3: {
        u32 L = 50, W = n / L;
        while (edges.size() < m) {
            u32 l = rnd(0, L - 2);
            add(l * W + rnd(1, W), (l + 1) * W + rnd(1, W));
        }
        std::lognormal_distribution<double> ln(0, 1.5);
        for (u32 v = 1; v <= n; ++v) w[v] = ln(rng);
        break;
    }
    case 4: { // spine every 1000th vertex, heavy; others light leaves
        u32 step = 1000;
        u32 prev = 0;
        for (u32 v = step; v <= n; v += step) { if (prev) add(prev, v); prev = v; }
        while (edges.size() < m) { u32 s = rnd(1, n / step) * step; u32 x = rnd(1, n); add(s, x); }
        for (u32 v = 1; v <= n; ++v) w[v] = (v % step == 0) ? 2000.0 : U(rng);
        break;
    }
    case 5:
        for (u32 v = 1; v < n && edges.size() < m; ++v) add(v, n);
        for (u32 v = 2; v < n && edges.size() < m; ++v) add(1, v);
        while (edges.size() < m) add(rnd(1, n), rnd(1, n));
        for (u32 v = 1; v <= n; ++v) w[v] = U(rng);
        break;
    case 6:
        while (edges.size() < m) add(rnd(1, n), rnd(1, n));
        for (u32 v = 1; v <= n; ++v) w[v] = U(rng);
        break;
    case 7: {
        while (edges.size() < m) add(rnd(1, n), rnd(1, n));
        for (u32 v = 1; v <= n; ++v) w[v] = (rng() % 2000 == 0) ? 20000.0 : U(rng);
        break;
    }
    }
    double sw = 0;
    for (u32 v = 1; v <= n; ++v) sw += w[v];
    std::shuffle(edges.begin(), edges.end(), rng);
    std::printf("%u %zu\n", n, edges.size());
    for (u32 v = 1; v <= n; ++v) {
        u64 c = (u64)(w[v] / sw * total);
        if (c > 100000000) c = 100000000;
        std::printf("%llu %llu\n", (unsigned long long)rng(), (unsigned long long)c);
    }
    for (auto [u, v] : edges) std::printf("%u %u\n", u, v);
}
