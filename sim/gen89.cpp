// gen89 kind seed log2total : test-8/9-like inputs (1-indexed edges, "seed cost" lines)
//   kind 9: layered 34 x 1928, 7 successors (span 1 w.p. 0.6, else geometric), costs uniform [0.2, 1.9] (relative)
//   kind 8: window DAG n=65536, out-degree U[0,12] to v+1..v+8000, 55% cost 2^19, rest uniform [2^19, 3.6e6]
#include <bits/stdc++.h>
using namespace std;
int main(int argc, char **argv) {
    if (argc < 4) return 1;
    int kind = atoi(argv[1]); mt19937_64 rng(atoll(argv[2])); double lt = atof(argv[3]);
    uint32_t WIN = argc > 4 ? atoi(argv[4]) : 8000, DEG = argc > 5 ? atoi(argv[5]) : 12;
    auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
    vector<pair<uint32_t, uint32_t>> E; vector<double> c; uint32_t n;
    if (kind == 9) {
        uint32_t L = 34, W = 1928, D = 7; n = L * W;
        for (uint32_t l = 0; l + 1 < L; ++l) for (uint32_t i = 0; i < W; ++i) {
            set<uint32_t> s; while (s.size() < D) { uint32_t sp = 1; while (U() > 0.6 && l + sp + 1 < L) ++sp; s.insert((l + sp) * W + rng() % W); }
            for (uint32_t v : s) E.push_back({l * W + i, v}); }
        for (uint32_t v = 0; v < n; ++v) c.push_back(0.2 + 1.7 * U());
    } else {
        n = 65536;
        for (uint32_t v = 0; v < n; ++v) { set<uint32_t> s; uint32_t d = rng() % (DEG + 1); for (uint32_t t = 0; t < d; ++t) { uint32_t w = v + 1 + rng() % WIN; if (w < n) s.insert(w); } for (uint32_t x : s) E.push_back({v, x}); }
        for (uint32_t v = 0; v < n; ++v) c.push_back(U() < 0.55 ? 524288.0 : 524288.0 + (3.6e6 - 524288.0) * U());
    }
    double tot = 0; for (double x : c) tot += x; double f = exp2(lt) / tot;
    string out; out += to_string(n) + " " + to_string(E.size()) + "\n"; char buf[64];
    for (uint32_t v = 0; v < n; ++v) { int k = snprintf(buf, 64, "%llu %u\n", (unsigned long long)(rng() >> 1), (uint32_t)max(1.0, c[v] * f)); out.append(buf, k); }
    for (auto [a, b] : E) { int k = snprintf(buf, 64, "%u %u\n", a + 1, b + 1); out.append(buf, k); }
    fwrite(out.data(), 1, out.size(), stdout);
}
