// t6stat: search cost-distribution models for test 6 (64 x 1024 layers, 6 successors in the next layer)
// matching the decoded features: q10/q50 = 0.51, q50/max = 0.063, total/cp = 161, mean = 2^36 / 65536.
#include <bits/stdc++.h>
using namespace std;
using u32 = uint32_t; using u64 = uint64_t;
int main(int argc, char **argv) {
    const u32 L = 64, W = 1024, n = L * W;
    for (int kind : {0, 1, 2}) for (double hf : {0.06, 0.08, 0.10, 0.12, 0.15}) for (double a : {1e6, 2e6, 4e6}) for (double sg : {0.52}) {
        mt19937_64 rng(7);
        auto U = [&]() { return (rng() >> 11) * 0x1.0p-53; };
        vector<vector<u32>> succ(n);
        for (u32 l = 0; l + 1 < L; ++l) for (u32 i = 0; i < W; ++i) { set<u32> s; while (s.size() < 6) s.insert((l + 1) * W + rng() % W); succ[l * W + i].assign(s.begin(), s.end()); }
        normal_distribution<double> N(0, 1);
        vector<double> c(n);
        const double mx = 9.4e6;
        for (auto &x : c) {
            if (U() < hf) { double u = U(); x = kind == 0 ? exp(log(a) + (log(mx) - log(a)) * u) : kind == 1 ? a + (mx - a) * u : a + (mx - a) * sqrt(u); }
            else x = 0.59e6 * exp(sg * N(rng));
            x = min(x, mx);
        }
        double tot = 0; for (auto x : c) tot += x;
        double f = 68719476736.0 / tot; for (auto &x : c) x *= f;
        vector<double> sc = c; sort(sc.begin(), sc.end());
        // tail: v depends on its successors; longest path
        vector<double> t(n, 0); double cp = 0;
        for (u32 v = n; v-- > 0;) { double b = 0; for (u32 s : succ[v]) b = max(b, t[s]); t[v] = b + c[v]; cp = max(cp, t[v]); }
        printf("kind %d hf %.2f a %.0e  q10/q50 %.3f q50/max %.4f max %.2fe6 ratio %.1f\n", kind, hf, a, sc[n / 10] / sc[n / 2], sc[n / 2] / sc.back(), sc.back() / 1e6,
               68719476736.0 / cp);
    }
}
