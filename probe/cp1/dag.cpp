// cp1: per-core speed probe (single dependent mix chain pinned to each allowed CPU)
#include <bits/stdc++.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
using u64 = std::uint64_t;
static inline u64 mix(u64 z) { z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ULL; z ^= z >> 27; z *= 0x94D049BB133111EBULL; z ^= z >> 31; return z; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static u64 sink;
static u64 chain(u64 x, u64 n) { for (u64 r = 0; r < n; ++r) { x = mix(x + 0x9E3779B97F4A7C15ULL + r); asm volatile("" : "+r"(x)); } return x; }
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
// ns per round over ~ms milliseconds after a warmup
static double rate(double ms, double warm = 5) {
  sink += chain(sink, (u64)(warm * 1e6 / 2.5));
  const u64 N = (u64)(ms * 1e6 / 2.5);
  double a = now(); sink += chain(sink + 1, N); double b = now();
  return (b - a) * 1e9 / N;
}
static std::vector<int> cpus;
static std::vector<std::string> mhz_snapshot() {
  std::vector<std::string> r; FILE *f = fopen("/proc/cpuinfo", "r"); if (!f) return r;
  char line[256]; while (fgets(line, sizeof line, f)) if (!strncmp(line, "cpu MHz", 7)) { char *p = strchr(line, ':'); r.push_back(p ? std::string(p + 2, strcspn(p + 2, "\n")) : "?"); }
  fclose(f); return r;
}
static void parallel(const std::vector<int> &set, double ms, const char *nm) {
  std::vector<double> res(set.size()); std::vector<std::string> snap;
  std::atomic<int> ready{0};
  std::vector<std::thread> th;
  for (size_t i = 0; i < set.size(); ++i) th.emplace_back([&, i] {
    pin(set[i]); ready++; while (ready.load() < (int)set.size()) {}
    res[i] = rate(ms);
    if (i == 0) snap = mhz_snapshot();
  });
  for (auto &t : th) t.join();
  printf("%-8s", nm); for (size_t i = 0; i < set.size(); ++i) printf(" %d:%.4f", set[i], res[i]); printf("\n");
  printf("  mhz:"); for (auto &s : snap) printf(" %s", s.c_str()); printf("\n");
}
int main() {
  cpu_set_t s; sched_getaffinity(0, sizeof s, &s);
  for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c);
  printf("cpus:"); for (int c : cpus) printf(" %d", c); printf("\n");
  { FILE *f = fopen("/proc/cpuinfo", "r"); char line[256]; int k = 0;
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "processor", 9) || !strncmp(line, "core id", 7) || !strncmp(line, "apicid", 6) || (k < 1 && !strncmp(line, "model name", 10))) { if (!strncmp(line, "model name", 10)) k++; line[strcspn(line, "\n")] = 0; printf("%s | ", line); }
    printf("\n"); if (f) fclose(f); }
  std::vector<int> ev, od; for (size_t i = 0; i < cpus.size(); ++i) (i % 2 ? od : ev).push_back(cpus[i]);
  for (int rep = 0; rep < 3; ++rep) {
    printf("rep %d solo:", rep);
    std::vector<int> ord = cpus; if (rep & 1) std::reverse(ord.begin(), ord.end());
    std::vector<double> r(64);
    std::vector<std::string> mz(64);
    for (int c : ord) { std::thread t([&] { pin(c); r[c] = rate(60); auto v = mhz_snapshot(); if ((size_t)c < v.size()) mz[c] = v[c]; }); t.join(); }
    for (int c : cpus) printf(" %d:%.4f(%s)", c, r[c], mz[c].c_str()); printf("\n");
    parallel(ev, 150, "even6");
    parallel(od, 150, "odd6");
    parallel(cpus, 150, "all12");
    { std::vector<int> two{cpus[0], cpus[cpus.size() / 2]}; parallel(two, 100, "two"); }
    for (int q = 0; q < 3; ++q) { // quick simultaneous detection: 0.5 ms warmup + 1 ms on one thread per core
      std::vector<double> res(ev.size()); std::atomic<int> ready{0}; std::vector<std::thread> th;
      for (size_t i = 0; i < ev.size(); ++i) th.emplace_back([&, i] { pin(ev[i]); ready++; while (ready.load() < (int)ev.size()) {} res[i] = rate(1.0, 0.5); });
      for (auto &t : th) t.join();
      printf("quick%d ", q); for (size_t i = 0; i < ev.size(); ++i) printf(" %d:%.4f", ev[i], res[i]); printf("\n");
    }
  }
  printf("sink %llu\n", (unsigned long long)sink);
}
