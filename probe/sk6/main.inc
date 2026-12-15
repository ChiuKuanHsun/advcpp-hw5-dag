int main() {
  std::vector<int> cpus;
  { cpu_set_t s; sched_getaffinity(0, sizeof s, &s); for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &s)) cpus.push_back(c); }
  std::printf("cpus %zu\n", cpus.size());
  std::vector<int> ev, od;
  for (size_t i = 0; i + 1 < cpus.size(); i += 2) { ev.push_back(cpus[i]); od.push_back(cpus[i + 1]); }
  if (ev.empty()) ev.push_back(cpus[0]);
  const u64 IT = std::getenv("SKIT") ? std::strtoull(std::getenv("SKIT"), nullptr, 10) : (1u << 22);
  struct Ck { const char *nm; KF a, b; };
  const Ck cks[] = {{"x24o0", x24o0, prodq<2, 4>}, {"x24o1", x24o1, prodq<2, 4>}, {"x24o2", x24o2, prodq<2, 4>}, {"x24m", x24m, prodq<2, 4>},
                    {"x36o0", x36o0, prodq<3, 6>}, {"x36o1", x36o1, prodq<3, 6>}, {"x26o0", x26o0, prodq<2, 6>}, {"x22o0", x22o0, prodq<2, 2>},
                    {"x25o0", x25o0, prodq<2, 5>}, {"lsy_2_2", lsy_2_2, prodq<2, 2>}};
  { int bad = 0; for (auto &c : cks) if (c.a(1000, 5) != c.b(1000, 5)) { ++bad; std::printf("ck mismatch %s\n", c.nm); } std::printf("ck bad %d\n", bad); }
  struct Var { const char *nm; KF f; int lanes; };
  const Var t12[] = {{"p24", prodq<2, 4>, 18}, {"x24o0", x24o0, 18}, {"x24o1", x24o1, 18}, {"x24o2", x24o2, 18}, {"x24m", x24m, 18},
                     {"p36", prodq<3, 6>, 27}, {"x36o0", x36o0, 27}, {"x36o1", x36o1, 27}, {"p26", prodq<2, 6>, 26}, {"x26o0", x26o0, 26},
                     {"p25", prodq<2, 5>, 22}, {"x25o0", x25o0, 22}};
  std::printf("T12 same kernel: A avg | B avg  lanes/ns per core\n");
  for (int rep = 0; rep < 2; ++rep) {
    for (auto &v : t12) {
      Res r = run(v.f, v.f, ev, od, IT, IT);
      std::printf("%-6s L%2d %.3f | %.3f  %.3f\n", v.nm, v.lanes, r.a_avg, r.b_avg, v.lanes / r.a_avg + v.lanes / r.b_avg);
      std::fflush(stdout);
    }
    std::printf("--\n");
  }
  const Var fa[] = {{"pS2Y2", prodq<2, 2>, 10}, {"x22o0", x22o0, 10}, {"LS2Y2", lsy_2_2, 10}, {"LY2", lsy_0_2, 8}, {"LS1Y2", lsy_1_2, 9},
                    {"pS1Y2", prodq<1, 2>, 9}, {"LS2Y1", lsy_2_1, 6}, {"LS1Y1", lsy_1_1, 5}, {"LY1", lsy_0_1, 4}};
  const Var fb[] = {{"p24", prodq<2, 4>, 18}, {"x24o0", x24o0, 18}};
  std::printf("FW pairs: A (FW kernel) avg | B (sibling) avg   A lanes/ns + B lanes/ns per core\n");
  for (int rep = 0; rep < 2; ++rep) {
    for (auto &b : fb)
      for (auto &a : fa) {
        Res r = run(a.f, b.f, ev, od, IT, IT / 2);
        std::printf("%-6s L%2d %.3f | %-5s %.3f  %.3f\n", a.nm, a.lanes, r.a_avg, b.nm, r.b_avg, a.lanes / r.a_avg + b.lanes / r.b_avg);
        std::fflush(stdout);
      }
    std::printf("--\n");
  }
  std::printf("sink %llu\n", (unsigned long long)sink.load());
}
