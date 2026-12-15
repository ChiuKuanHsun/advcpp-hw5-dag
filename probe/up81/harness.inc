// ---- up81 harness: v71 lockstep asm aligned/cohort kernels (DAG_XAMIN) and vector-only LW sibling (DAG_NOLWSIB) ----
#include <sys/wait.h>
#include <fcntl.h>
#include <random>
static double up_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static int make_fd(int L, int W, int D, double oct, double total) {
  std::mt19937_64 rng(7 + L + D);
  auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
  std::uint32_t n = L * W;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> E;
  for (int l = 0; l + 1 < L; ++l) for (int i = 0; i < W; ++i) {
    std::uint32_t p[16]; int np = 0;
    while (np < D) { std::uint32_t v = (l + 1) * W + rng() % W; bool d = false; for (int q = 0; q < np; ++q) d |= p[q] == v; if (!d) p[np++] = v; }
    for (int q = 0; q < np; ++q) E.push_back({(std::uint32_t)(l * W + i), p[q]});
  }
  std::sort(E.begin(), E.end());
  std::vector<double> c(n); double tot = 0;
  for (auto &x : c) { x = std::exp2(oct * U()); tot += x; }
  std::string out; out.reserve(16u << 20);
  out += std::to_string(n) + " " + std::to_string(E.size()) + "\n";
  char buf[64];
  for (std::uint32_t v = 0; v < n; ++v) { int k = std::snprintf(buf, 64, "%llu %u\n", (unsigned long long)(rng() >> 1), (unsigned)std::max(1.0, c[v] * total / tot)); out.append(buf, k); }
  for (auto [a, b] : E) { int k = std::snprintf(buf, 64, "%u %u\n", a + 1, b + 1); out.append(buf, k); }
  int fd = memfd_create("in", 0);
  (void)!write(fd, out.data(), out.size());
  return fd;
}
static int make_k(int kind, std::uint32_t win, std::uint32_t deg) {
    std::mt19937_64 rng(4242);
    auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> E;
    std::vector<double> c;
    std::uint32_t n;
    if (kind == 40) { // layered L = win layers x W = deg, 6 random successors in the next layer, cost 2^20
        const std::uint32_t L = win, W = deg, D = 6;
        n = L * W;
        for (std::uint32_t l = 0; l + 1 < L; ++l)
            for (std::uint32_t i = 0; i < W; ++i) {
                std::uint32_t s[8]; std::uint32_t k = 0;
                while (k < D) { std::uint32_t t = (l + 1) * W + rng() % W; bool dup = false; for (std::uint32_t q = 0; q < k; ++q) dup |= s[q] == t; if (!dup) s[k++] = t; }
                std::sort(s, s + k);
                for (std::uint32_t q = 0; q < k; ++q) E.push_back({l * W + i, s[q]});
            }
        for (std::uint32_t v = 0; v < n; ++v) c.push_back(1.0);
    } else if (kind == 9) {
        const std::uint32_t L = 34, W = 1928, D = 7;
        n = L * W;
        for (std::uint32_t l = 0; l + 1 < L; ++l)
            for (std::uint32_t i = 0; i < W; ++i) {
                std::uint32_t s[8]; std::uint32_t k = 0;
                while (k < D) { std::uint32_t sp = 1; while (U() > 0.6 && l + sp + 1 < L) ++sp; std::uint32_t t = (l + sp) * W + rng() % W; bool dup = false; for (std::uint32_t q = 0; q < k; ++q) dup |= s[q] == t; if (!dup) s[k++] = t; }
                std::sort(s, s + k);
                for (std::uint32_t q = 0; q < k; ++q) E.push_back({l * W + i, s[q]});
            }
        for (std::uint32_t v = 0; v < n; ++v) c.push_back(0.2 + 1.7 * U());
    } else {
        n = 65536;
        for (std::uint32_t v = 0; v < n; ++v) {
            std::uint32_t s[64]; std::uint32_t k = 0, d = rng() % (deg + 1);
            for (std::uint32_t t = 0; t < d; ++t) { std::uint32_t w = v + 1 + rng() % win; if (w >= n) continue; bool dup = false; for (std::uint32_t q = 0; q < k; ++q) dup |= s[q] == w; if (!dup) s[k++] = w; }
            std::sort(s, s + k);
            for (std::uint32_t q = 0; q < k; ++q) E.push_back({v, s[q]});
        }
        for (std::uint32_t v = 0; v < n; ++v) c.push_back(U() < 0.55 ? 524288.0 : 524288.0 + (3.6e6 - 524288.0) * U());
    }
    double tot = 0; for (double x : c) tot += x;
    const double f = kind == 40 ? 1048576.0 : 68719476736.0 / tot;
    std::string out; out.reserve(32u << 20);
    out += std::to_string(n) + " " + std::to_string(E.size()) + "\n";
    char buf[64];
    for (std::uint32_t v = 0; v < n; ++v) { int k = std::snprintf(buf, 64, "%llu %u\n", (unsigned long long)(rng() >> 1), (std::uint32_t)std::max(1.0, c[v] * f)); out.append(buf, k); }
    for (auto [a, b] : E) { int k = std::snprintf(buf, 64, "%u %u\n", a + 1, b + 1); out.append(buf, k); }
    int fd = memfd_create("in", 0);
    if (write(fd, out.data(), out.size()) != (ssize_t)out.size()) std::printf("write fail\n");
    return fd;
}
int main() {
  if (std::getenv("DAG_CHILD")) return dag_main();
  struct Var { const char *nm; const char *env; };
  const Var vx[] = {{"v71", nullptr}, {"nox", "DAG_XAMIN=9"}, {"x8", "DAG_XAMIN=8"}, {"x1", "DAG_XAMIN=1"}};
  const Var vl[] = {{"v71", nullptr}, {"nosib", "DAG_NOLWSIB=1"}};
  struct Tc { const char *nm; int kind; const Var *vs; int nv; int reps; };
  const Tc ts[] = {{"t3", 0, vx, 4, 2}, {"g8a", 8, vx, 4, 2}, {"t9", 9, vx, 4, 2}, {"t7", 7, vl, 2, 3}};
  for (const Tc &t : ts) {
    int fd = t.kind == 0 ? make_fd(64, 1024, 6, 0, 68719476736.0) : t.kind == 7 ? make_fd(64, 1024, 6, 24, 68719476736.0)
           : t.kind == 8 ? make_k(8, 6000, 12) : make_k(9, 0, 0);
    std::printf("%-4s:", t.nm);
    for (int rp = 0; rp < t.reps; ++rp)
      for (int q0 = 0; q0 < t.nv; ++q0) {
        const Var &v = t.vs[rp & 1 ? t.nv - 1 - q0 : q0];
        lseek(fd, 0, SEEK_SET);
        int pfd[2]; if (pipe(pfd)) return 1;
        double a = up_now();
        pid_t pid = fork();
        if (pid == 0) {
          dup2(fd, 0); dup2(pfd[1], 2); close(pfd[0]);
          int nul = open("/dev/null", O_WRONLY); dup2(nul, 1);
          setenv("DAG_CHILD", "1", 1); setenv("DAG_CFGDBG", "1", 1);
          if (v.env) { static char eb[64]; std::snprintf(eb, sizeof eb, "%s", v.env); putenv(eb); }
          char *args[] = {(char *)"/proc/self/exe", nullptr};
          execv("/proc/self/exe", args);
          _exit(127);
        }
        close(pfd[1]);
        int st = 0; waitpid(pid, &st, 0);
        double b = up_now();
        char msg[256] = {0}; ssize_t k = read(pfd[0], msg, sizeof msg - 1); (void)k; close(pfd[0]);
        for (char *p = msg; *p; ++p) if (*p == 10) *p = ' ';
        std::printf(" | %s %.0f%s%s", v.nm, b - a, t.kind == 7 ? " " : "", t.kind == 7 ? msg : "");
        std::fflush(stdout);
      }
    std::printf("\n");
    close(fd);
  }
}
