// ---- up76 harness: fork+exec children on in-memory synthetic graphs, wall time per variant ----
#include <sys/wait.h>
#include <fcntl.h>
#include <random>
static double up_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static int make_fd(int kind) {
  std::mt19937_64 rng(4242);
  auto U = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
  std::vector<std::pair<std::uint32_t, std::uint32_t>> E; std::vector<double> c; std::uint32_t n; double total;
  if (kind == 121 || kind == 122) {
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
    for (std::uint32_t l = 0; l + 1 < L; ++l) for (std::uint32_t i = 0; i < W; ++i) E.push_back({l * W + i, (l + 1) * W + i});
    for (std::uint32_t v = 0; v < n; ++v) c.push_back(1.0);
  }
  std::sort(E.begin(), E.end());
  double tot = 0; for (double x : c) tot += x;
  const double f = total / tot;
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
  struct Tc { const char *nm; int kind; int nv; Var v[4]; };
  const Tc ts[] = {
    {"t10", 10, 3, {{"v67", nullptr}, {"nopy2", "DAG_NOPY2=1"}, {"ps2", "DAG_PS=2"}}},
    {"c121", 121, 2, {{"v67", nullptr}, {"old", "DAG_PAIROLD=1"}}},
    {"c111", 111, 2, {{"v67", nullptr}, {"old", "DAG_PAIROLD=1"}}},
  };
  for (const Tc &t : ts) {
    int fd = make_fd(t.kind);
    std::printf("%-4s:", t.nm);
    for (int rp = 0; rp < 2; ++rp)
      for (int q = 0; q < t.nv; ++q) {
        const Var &v = t.v[rp ? t.nv - 1 - q : q];
        lseek(fd, 0, SEEK_SET);
        int pfd[2]; if (pipe(pfd)) return 1;
        double a = up_now();
        pid_t pid = fork();
        if (pid == 0) {
          dup2(fd, 0); dup2(pfd[1], 2); close(pfd[0]);
          int nul = open("/dev/null", O_WRONLY); dup2(nul, 1);
          setenv("DAG_CHILD", "1", 1); setenv("DAG_CFGDBG", "1", 1);
          if (v.env) { static char eb[256]; std::snprintf(eb, sizeof eb, "%s", v.env); putenv(eb); }
          char *args[] = {(char *)"/proc/self/exe", nullptr};
          execv("/proc/self/exe", args);
          _exit(127);
        }
        close(pfd[1]);
        int st = 0; waitpid(pid, &st, 0);
        double b = up_now();
        char msg[512] = {0}; ssize_t k = read(pfd[0], msg, sizeof msg - 1); (void)k; close(pfd[0]);
        for (char *p = msg; *p; ++p) if (*p == 10) *p = ' ';
        std::printf(" | %s %.0f [%s]", v.nm, b - a, msg);
        std::fflush(stdout);
      }
    std::printf("\n");
    std::fflush(stdout);
    close(fd);
  }
}
