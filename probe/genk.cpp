// genk <k chains> <chain length> <cost per chain vertex> <background vertices> <background total> <extra edges> <seed>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <set>
#include <algorithm>
int main(int c, char **v) {
    int k = atoi(v[1]), L = atoi(v[2]); unsigned long long cc = strtoull(v[3], 0, 10); int nb = atoi(v[4]);
    double bt = atof(v[5]); int me = atoi(v[6]); std::mt19937_64 r(atoi(v[7]));
    int n = k * L + nb;
    std::vector<int> id(n); for (int i = 0; i < n; i++) id[i] = i + 1; std::shuffle(id.begin(), id.end(), r);
    std::vector<int> ord(n); for (int i = 0; i < n; i++) ord[i] = i; // vertex i gets label sorted later
    std::vector<unsigned long long> cost(n + 1);
    std::set<std::pair<int,int>> E;
    // chain j: vertices with labels chosen increasing: pick positions spread over [1,n]
    std::vector<int> lab(n); for (int i = 0; i < n; i++) lab[i] = i + 1; std::shuffle(lab.begin(), lab.end(), r);
    int p = 0;
    for (int j = 0; j < k; j++) {
        std::vector<int> ch(lab.begin() + p, lab.begin() + p + L); p += L; std::sort(ch.begin(), ch.end());
        for (int i = 0; i < L; i++) { cost[ch[i]] = cc; if (i) E.insert({ch[i - 1], ch[i]}); }
    }
    for (int i = p; i < n; i++) cost[lab[i]] = (unsigned long long)(bt / nb * 2 * std::uniform_real_distribution<double>(0, 1)(r));
    while ((int)E.size() < (int)(k * (L - 1)) + me) { int a = r() % n + 1, b = r() % n + 1; if (a == b) continue; if (a > b) std::swap(a, b); if (cost[a] == cc && cost[b] == cc) continue; E.insert({a, b}); }
    printf("%d %zu\n", n, E.size());
    for (int i = 1; i <= n; i++) printf("%llu %llu\n", (unsigned long long)r(), std::min(cost[i], 100000000ULL));
    std::vector<std::pair<int,int>> ev(E.begin(), E.end()); std::shuffle(ev.begin(), ev.end(), r);
    for (auto [a, b] : ev) printf("%d %d\n", a, b);
}
