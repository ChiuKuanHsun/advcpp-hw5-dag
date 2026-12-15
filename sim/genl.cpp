// genl L W D clo chi seed [p] : layered DAG, L layers of W, each vertex D distinct successors in later layers
// (span 1 with prob p, else geometric), costs log-uniform in [clo, chi] (equal when clo == chi)
#include <bits/stdc++.h>
using namespace std;
int main(int argc, char **argv) {
    if (argc < 7) return 1;
    uint32_t L = atoi(argv[1]), W = atoi(argv[2]), D = atoi(argv[3]);
    double clo = atof(argv[4]), chi = atof(argv[5]);
    mt19937_64 rng(atoll(argv[6]));
    double p = argc > 7 ? atof(argv[7]) : 1.0;
    uint32_t n = L * W;
    vector<pair<uint32_t, uint32_t>> E;
    for (uint32_t l = 0; l + 1 < L; ++l)
        for (uint32_t i = 0; i < W; ++i) {
            uint32_t u = l * W + i;
            set<uint32_t> s;
            while (s.size() < min<uint32_t>(D, W)) {
                uint32_t sp = 1;
                while (p < 1 && (rng() % 1000000) / 1e6 > p && l + sp + 1 < L) ++sp;
                s.insert((l + sp) * W + rng() % W);
            }
            for (uint32_t v : s) E.push_back({u + 1, v + 1});
        }
    string out;
    out.reserve(64u << 20);
    out += to_string(n) + " " + to_string(E.size()) + "\n";
    char buf[64];
    const double la = log(clo), lb = log(chi);
    for (uint32_t v = 0; v < n; ++v) {
        uint32_t c = clo == chi ? (uint32_t)clo : (uint32_t)exp(la + (lb - la) * (double)(rng() >> 11) * 0x1.0p-53);
        int k = snprintf(buf, 64, "%llu %u\n", (unsigned long long)(rng() >> 1), c);
        out.append(buf, k);
    }
    for (auto [a, b] : E) { int k = snprintf(buf, 64, "%u %u\n", a, b); out.append(buf, k); }
    fwrite(out.data(), 1, out.size(), stdout);
}
