// ---- ovh harness: fork+exec children (instrumented v65) on in-memory synthetic graphs ----
#include <sys/wait.h>
#include <fcntl.h>
#include <random>
static double up_now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
// layered L x W, D distinct random out-edges into the next layer; cost: uniform C (oct 0) or C * 2^(oct*U)
static int make_fd(int L, int W, int D, double oct, double total, int jitter) {
  std::mt19937_64 rng(7 + L);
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
  for (auto &x : c) { x = oct > 0 ? std::exp2(oct * U()) : (jitter ? 0.5 + U() : 1.0); tot += x; }
  std::string out; out.reserve(16u << 20);
  out += std::to_string(n) + " " + std::to_string(E.size()) + "\n";
  char buf[64];
  for (std::uint32_t v = 0; v < n; ++v) { int k = std::snprintf(buf, 64, "%llu %u\n", (unsigned long long)(rng() >> 1), (unsigned)std::max(1.0, c[v] * total / tot)); out.append(buf, k); }
  for (auto [a, b] : E) { int k = std::snprintf(buf, 64, "%u %u\n", a + 1, b + 1); out.append(buf, k); }
  int fd = memfd_create("in", 0);
  if (write(fd, out.data(), out.size()) != (ssize_t)out.size()) std::printf("write fail\n");
  return fd;
}
int main() {
  if (std::getenv("DAG_CHILD")) return dag_main();
  struct Tc { const char *nm; int L, W, D; double oct, total; int jit; };
  const Tc ts[] = {
    {"t3", 64, 1024, 6, 0, 4294967296.0, 0},       // wave_sync (cost 2^16)
    {"t6", 64, 1024, 6, 13, 8589934592.0, 0},      // general, FW / LW
    {"t7", 64, 1024, 10, 24, 8589934592.0, 0},     // general, LW
    {"t10", 1024, 64, 3, 2, 8589934592.0, 0},      // general, cfg 8
    {"t9", 32, 2048, 7, 0, 34359738368.0, 1},      // cohort
  };
  for (const Tc &t : ts) {
    int fd = make_fd(t.L, t.W, t.D, t.oct, t.total, t.jit);
    for (int rp = 0; rp < 3; ++rp) {
      lseek(fd, 0, SEEK_SET);
      int pfd[2]; if (pipe(pfd)) return 1;
      double a = up_now();
      pid_t pid = fork();
      if (pid == 0) {
        dup2(fd, 0); dup2(pfd[1], 2); close(pfd[0]);
        int nul = open("/dev/null", O_WRONLY); dup2(nul, 1);
        setenv("DAG_CHILD", "1", 1); setenv("DAG_TIM", "1", 1);
        char *args[] = {(char *)"/proc/self/exe", nullptr};
        execv("/proc/self/exe", args);
        _exit(127);
      }
      close(pfd[1]);
      int st = 0; waitpid(pid, &st, 0);
      double b = up_now();
      char msg[1024] = {0}; ssize_t k = read(pfd[0], msg, sizeof msg - 1); (void)k; close(pfd[0]);
      for (char *p = msg; *p; ++p) if (*p == 10) *p = ' ';
      std::printf("%-3s wall %.2f | %s\n", t.nm, b - a, msg);
      std::fflush(stdout);
    }
    close(fd);
  }
}
