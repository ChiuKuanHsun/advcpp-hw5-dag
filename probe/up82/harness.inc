// ---- up82 harness: FW / LW parameter sweep on test-6/7-like graphs with the v71 kernels ----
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
int main() {
  if (std::getenv("DAG_CHILD")) return dag_main();
  struct Var { const char *nm; const char *env; };
  const Var v6[] = {{"def", nullptr}, {"fw1", "DAG_LW=1"}, {"fw3", "DAG_LW=3"}, {"cap8", "DAG_LWCAP=8"}, {"cap12", "DAG_LWCAP=12"}, {"m4", "DAG_MODE=4"}};
  const Var v7[] = {{"def", nullptr}, {"lw1", "DAG_LW=1"}, {"lw2", "DAG_LW=2"}, {"lw5", "DAG_LW=5"}, {"m4", "DAG_MODE=4"}, {"m19", "DAG_MODE=19"}};
  struct Tc { const char *nm; double oct; int D; const Var *vs; int nv; };
  const Tc ts[] = {{"t6", 13, 6, v6, 6}, {"t7", 24, 6, v7, 6}};
  for (const Tc &t : ts) {
    int fd = make_fd(64, 1024, t.D, t.oct, 68719476736.0);
    std::printf("%-4s:", t.nm);
    for (int rp = 0; rp < 2; ++rp)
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
        int cf = -1; std::sscanf(msg, "cfg %d", &cf);
        std::printf(" | %s %.0f c%d", v.nm, b - a, cf);
        std::fflush(stdout);
      }
    std::printf("\n");
    close(fd);
  }
}
