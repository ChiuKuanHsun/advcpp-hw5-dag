// Standalone student starter: edit solve() near the end and submit this file.
// Student starter: the sequential scheduler is correct but may exceed the time limit.
#ifndef DAG_REFERENCE_COMMON_HPP
#define DAG_REFERENCE_COMMON_HPP

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace dag {

constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;

inline std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

class Input {
    char buffer[1 << 20];
    std::size_t position = 0, size = 0;

    int get() {
        if (position == size) {
            size = std::fread(buffer, 1, sizeof buffer, stdin);
            position = 0;
            if (size == 0)
                return EOF;
        }
        return static_cast<unsigned char>(buffer[position++]);
    }

  public:
    template <class Unsigned>
    bool read(Unsigned &value) {
        static_assert(std::numeric_limits<Unsigned>::is_integer &&
                      !std::numeric_limits<Unsigned>::is_signed);
        int c;
        do {
            c = get();
        } while (c != EOF && c <= ' ');
        if (c < '0' || c > '9')
            return false;
        value = 0;
        do {
            unsigned digit = c - '0';
            if (value > (std::numeric_limits<Unsigned>::max() - digit) / 10)
                return false;
            value = value * 10 + digit;
            c = get();
        } while (c >= '0' && c <= '9');
        return c == EOF ? !std::ferror(stdin) : c <= ' ';
    }
};

struct Graph {
    std::uint32_t n;
    std::vector<std::uint64_t> seed;
    std::vector<std::uint32_t> cost, out_off, out_to, in_off, in_from;
};

inline Graph read_graph() {
    static Input input;
    std::uint32_t n, m;
    if (!input.read(n) || !input.read(m) || n == 0 || n > 200000 || m > 2000000)
        throw std::runtime_error("Invalid graph header");
    Graph g{n, std::vector<std::uint64_t>(n), std::vector<std::uint32_t>(n),
            std::vector<std::uint32_t>(n + 1), std::vector<std::uint32_t>(m),
            std::vector<std::uint32_t>(n + 1), std::vector<std::uint32_t>(m)};
    for (std::uint32_t v = 0; v < n; ++v)
        if (!input.read(g.seed[v]) || !input.read(g.cost[v]) || g.cost[v] > 100000000)
            throw std::runtime_error("Invalid vertex seed or cost");

    struct Edge {
        std::uint32_t from, to;
    };
    std::vector<Edge> edges(m);
    for (auto &edge : edges) {
        if (!input.read(edge.from) || !input.read(edge.to) ||
            edge.from == 0 || edge.from >= edge.to || edge.to > n)
            throw std::runtime_error("Invalid graph edge");
        --edge.from;
        --edge.to;
        ++g.out_off[edge.from + 1];
        ++g.in_off[edge.to + 1];
    }
    for (std::uint32_t v = 1; v <= n; ++v) {
        g.out_off[v] += g.out_off[v - 1];
        g.in_off[v] += g.in_off[v - 1];
    }
    auto out_cursor = g.out_off;
    auto in_cursor = g.in_off;
    for (const auto &edge : edges) {
        g.out_to[out_cursor[edge.from]++] = edge.to;
        g.in_from[in_cursor[edge.to]++] = edge.from;
    }
    return g;
}

struct State {
    std::vector<std::uint32_t> level;
    std::vector<std::uint64_t> hash;

    explicit State(std::uint32_t n) : level(n), hash(n) {}
};

inline void evaluate_vertex(const Graph &g, State &state, std::uint32_t v) {
    std::uint32_t level = 0;
    std::uint64_t x = g.seed[v] ^ ((std::uint64_t(v) + 1) * GOLDEN);
    for (auto e = g.out_off[v]; e < g.out_off[v + 1]; ++e) {
        auto successor = g.out_to[e];
        level = std::max(level, state.level[successor] + 1);
        x ^= state.hash[successor];
    }
    for (std::uint32_t round = 0; round < g.cost[v]; ++round)
        x = mix(x + GOLDEN + round);
    state.level[v] = level;
    state.hash[v] = x;
}

inline int run_reference(void (*solve)(const Graph &, State &)) {
    try {
        auto graph = read_graph();
        State state(graph.n);
        solve(graph, state);
        std::uint32_t longest = 0;
        std::uint64_t checksum = 0;
        for (std::uint32_t v = 0; v < graph.n; ++v) {
            longest = std::max(longest, state.level[v]);
            checksum += mix(state.hash[v] + std::uint64_t(v) + 1);
        }
        std::printf("%" PRIu32 " %" PRIu64 "\n", longest, checksum);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}

} // namespace dag
#endif
#include <omp.h>

using namespace dag;
#include <sched.h>
#include <cstring>
#include <immintrin.h>
#include <chrono>

// ---------- Parallel scheduler ----------
// * pending[v] = out-degree; the thread whose fetch_sub brings it to 0 owns v (acq_rel gives
//   visibility of all successor level/hash writes).
// * Ready heavy vertices go to a global max-heap keyed by tail[v] (longest cost path from v
//   through its predecessors) so the critical path starts first.
// * Each worker runs several independent mix chains at once: up to 4 scalar lanes (lowest latency,
//   used for the highest-priority vertices) plus up to 4*VMAX lanes packed into AVX2 vectors
//   (64-bit multiply emulated with 32-bit vpmuludq; ~2.5x the scalar throughput on the judge).
// * If the critical path dominates (little parallel slack) only scalar lanes are used and one
//   worker per physical core runs, so the critical chain is never slowed by co-scheduled work.
// * Light vertices (cost < LIGHT) are evaluated inline by the thread that unlocked them when it
//   has no running lanes; otherwise they are placed into free lanes or published.
#ifndef SCALAR_LANES
#define SCALAR_LANES 4
#endif
#ifndef VMAX
#define VMAX 2
#endif
#ifndef NOAVX_LANES
#define NOAVX_LANES 6
#endif
#ifndef LIGHT
#define LIGHT 256
#endif
#ifndef CHUNK
#define CHUNK 4096
#endif

static unsigned parse_env_threads() {
    if (const char *s = std::getenv("DAG_THREADS")) {
        int t = std::atoi(s);
        if (t > 0) return t;
    }
    return 0;
}

// logical: usable CPUs (affinity, cgroup quota). physical: one per physical core.
static void cpu_counts(unsigned &logical, unsigned &physical) {
    unsigned c = 0;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) c = CPU_COUNT(&set);
    if (c == 0) c = std::thread::hardware_concurrency();
    if (c == 0) c = 12;
    if (FILE *f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
        char q[32] = {0};
        unsigned long long period = 0;
        if (std::fscanf(f, "%31s %llu", q, &period) == 2 && q[0] != 'm' && period > 0) {
            unsigned long long quota = std::strtoull(q, nullptr, 10);
            unsigned lim = (unsigned)((quota + period - 1) / period);
            if (lim > 0 && lim < c) c = lim;
        }
        std::fclose(f);
    }
    logical = physical = c;
    if (FILE *f = std::fopen("/proc/cpuinfo", "r")) {
        char line[512];
        unsigned siblings = 0, cores = 0;
        while (std::fgets(line, sizeof line, f) && !(siblings && cores)) {
            if (!std::strncmp(line, "siblings", 8)) siblings = std::strtoul(std::strchr(line, ':') + 1, nullptr, 10);
            else if (!std::strncmp(line, "cpu cores", 9)) cores = std::strtoul(std::strchr(line, ':') + 1, nullptr, 10);
        }
        std::fclose(f);
        if (cores > 0 && siblings > cores) physical = std::max(1u, c * cores / siblings);
    }
}

struct Lane {
    std::uint64_t x;
    std::uint32_t v, level, round, cost;
};

// ---- scalar kernel: N chains interleaved ----
template <int N>
static inline void run_scalar(Lane *L, std::uint32_t steps) {
    std::uint64_t x[N], b[N];
    for (int i = 0; i < N; ++i) { x[i] = L[i].x; b[i] = GOLDEN + L[i].round; }
    for (std::uint32_t r = 0; r < steps; ++r) {
#pragma GCC unroll 8
        for (int i = 0; i < N; ++i) x[i] = mix(x[i] + b[i] + r);
    }
    for (int i = 0; i < N; ++i) { L[i].x = x[i]; L[i].round += steps; }
}

static void run_scalar_k(Lane *L, int k, std::uint32_t steps) {
    switch (k) {
    case 1: run_scalar<1>(L, steps); break;
    case 2: run_scalar<2>(L, steps); break;
    case 3: run_scalar<3>(L, steps); break;
    case 4: run_scalar<4>(L, steps); break;
    case 5: run_scalar<5>(L, steps); break;
    case 6: run_scalar<6>(L, steps); break;
    }
}

// ---- AVX2 kernel: S scalar chains (lanes 0..S-1) + V vectors of 4 chains (lanes base..base+4V-1) ----
__attribute__((target("avx2"))) static inline __m256i mul64c(__m256i x, __m256i lo, __m256i hi) {
    __m256i p0 = _mm256_mul_epu32(x, lo);
    __m256i p1 = _mm256_mul_epu32(x, hi);
    __m256i p2 = _mm256_mul_epu32(_mm256_srli_epi64(x, 32), lo);
    return _mm256_add_epi64(p0, _mm256_slli_epi64(_mm256_add_epi64(p1, p2), 32));
}
__attribute__((target("avx2"))) static inline __m256i vmix(__m256i x) {
    const __m256i c1lo = _mm256_set1_epi64x(0x1CE4E5B9ULL), c1hi = _mm256_set1_epi64x(0xBF58476DULL);
    const __m256i c2lo = _mm256_set1_epi64x(0x133111EBULL), c2hi = _mm256_set1_epi64x(0x94D049BBULL);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 30));
    x = mul64c(x, c1lo, c1hi);
    x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 27));
    x = mul64c(x, c2lo, c2hi);
    return _mm256_xor_si256(x, _mm256_srli_epi64(x, 31));
}
template <int S, int V>
__attribute__((target("avx2"))) static void run_mixed(Lane *L, Lane *VL, std::uint32_t steps) {
    std::uint64_t x[S > 0 ? S : 1], b[S > 0 ? S : 1];
    __m256i vx[V], vb[V];
    for (int i = 0; i < S; ++i) { x[i] = L[i].x; b[i] = GOLDEN + L[i].round; }
    for (int j = 0; j < V; ++j) {
        const Lane *q = VL + 4 * j;
        vx[j] = _mm256_set_epi64x(q[3].x, q[2].x, q[1].x, q[0].x);
        vb[j] = _mm256_set_epi64x(GOLDEN + q[3].round, GOLDEN + q[2].round, GOLDEN + q[1].round, GOLDEN + q[0].round);
    }
    const __m256i one = _mm256_set1_epi64x(1);
    for (std::uint32_t r = 0; r < steps; ++r) {
#pragma GCC unroll 4
        for (int j = 0; j < V; ++j) { vx[j] = vmix(_mm256_add_epi64(vx[j], vb[j])); vb[j] = _mm256_add_epi64(vb[j], one); }
#pragma GCC unroll 4
        for (int i = 0; i < S; ++i) x[i] = mix(x[i] + b[i] + r);
    }
    for (int i = 0; i < S; ++i) { L[i].x = x[i]; L[i].round += steps; }
    alignas(32) std::uint64_t t[4];
    for (int j = 0; j < V; ++j) {
        _mm256_store_si256(reinterpret_cast<__m256i *>(t), vx[j]);
        Lane *q = VL + 4 * j;
        for (int k = 0; k < 4; ++k) { q[k].x = t[k]; q[k].round += steps; }
    }
}

static void run_mixed_sv(Lane *L, int s, Lane *VL, int v, std::uint32_t steps) {
#define MX(S_, V_) case (S_) * 8 + (V_): run_mixed<S_, V_>(L, VL, steps); break;
    switch (s * 8 + v) {
        MX(0, 1) MX(1, 1) MX(2, 1) MX(3, 1) MX(4, 1)
        MX(0, 2) MX(1, 2) MX(2, 2) MX(3, 2) MX(4, 2)
#if VMAX > 2
        MX(0, 3) MX(1, 3) MX(2, 3) MX(3, 3) MX(4, 3)
        MX(0, 4) MX(1, 4) MX(2, 4) MX(3, 4) MX(4, 4)
#endif
    }
#undef MX
}

static int g_force_threads = 0, g_force_mode = 0; // probe hooks (0 = automatic)

#ifndef RECHECK
#define RECHECK 32768 // rounds between critical-path re-evaluations
#endif
#ifndef CRIT_PCT
#define CRIT_PCT 95
#endif
#ifndef LAT_MAX
#define LAT_MAX 2 // workers allowed in critical-chain isolation at the same time
#endif
#ifndef LAT_LANES
#define LAT_LANES 1
#endif
// judge-measured costs (ns per round) of the throughput configuration (12 thr, 4 scalar + 8 vector)
static constexpr double AGG_TP = 0.0465, STEP_TP = 6.70;

// (physical id, core id) of every logical CPU, to find SMT siblings
static std::vector<long> core_keys(int max_cpu) {
    std::vector<long> key(max_cpu, -1);
    if (FILE *f = std::fopen("/proc/cpuinfo", "r")) {
        char line[512];
        long proc = -1, phys = 0;
        while (std::fgets(line, sizeof line, f)) {
            const char *c = std::strchr(line, ':');
            if (!c) continue;
            long val = std::strtol(c + 1, nullptr, 10);
            if (!std::strncmp(line, "processor", 9)) proc = val, phys = 0;
            else if (!std::strncmp(line, "physical id", 11)) phys = val;
            else if (!std::strncmp(line, "core id", 7) && proc >= 0 && proc < max_cpu) key[proc] = phys * 100000 + val;
        }
        std::fclose(f);
    }
    return key;
}

void solve(const Graph &g, State &state) {
    const std::uint32_t n = g.n;
    std::vector<std::uint64_t> tail(n);
    for (std::uint32_t v = 0; v < n; ++v) {
        std::uint64_t b = 0;
        for (auto e = g.in_off[v]; e < g.in_off[v + 1]; ++e) b = std::max(b, tail[g.in_from[e]]);
        tail[v] = b + g.cost[v] + 64;
    }
    unsigned logical, physical;
    cpu_counts(logical, physical);
    std::uint64_t total = 0;
    for (std::uint32_t v = 0; v < n; ++v) total += g.cost[v];
    const bool avx2 = __builtin_cpu_supports("avx2");

    // Default: throughput configuration on all logical CPUs (4 scalar + 8 AVX2 lanes per worker) plus
    // dynamic critical-chain isolation. DAG_MODE=1..5 forces a static configuration (for testing).
    struct Config { int threads_kind; int s, v; }; // threads_kind: 0 logical, 1 physical
    static const Config configs[] = {{0, 4, 2}, {1, 4, 2}, {1, 4, 0}, {1, 2, 0}, {1, 1, 0}};
    int forced = 0;
    if (const char *m = std::getenv("DAG_MODE")) if (int f = std::atoi(m); f >= 1 && f <= 5) forced = f;
    if (g_force_mode) forced = g_force_mode;
    Config cfg = forced ? configs[forced - 1] : configs[0];
    if (!avx2 && cfg.v) cfg = Config{0, NOAVX_LANES, 0};
    const bool dyn = !forced;
    unsigned T = cfg.threads_kind ? physical : logical;
    if (unsigned e = parse_env_threads()) T = e;
    if (g_force_threads) T = g_force_threads;
    const int scap = cfg.s;
    const int vcap = 4 * cfg.v;
    const int cap = scap + vcap;

    // pin workers to CPUs and find each worker's SMT sibling worker
    std::vector<int> cpu_of(T, -1), sibling(T, -1);
    {
        cpu_set_t set;
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &set)) cpus.push_back(i);
        if (!cpus.empty() && cpus.size() >= T) {
            auto key = core_keys(cpus.back() + 1);
            for (unsigned w = 0; w < T; ++w) cpu_of[w] = cpus[w];
            for (unsigned w = 0; w < T; ++w)
                for (unsigned o = 0; o < T; ++o)
                    if (o != w && key[cpu_of[w]] >= 0 && key[cpu_of[w]] == key[cpu_of[o]]) { sibling[w] = o; break; }
        }
    }

    std::vector<std::atomic<std::uint32_t>> pending(n);
    using Item = std::pair<std::uint64_t, std::uint32_t>;
    std::vector<Item> heap;
    for (std::uint32_t v = 0; v < n; ++v) {
        std::uint32_t d = g.out_off[v + 1] - g.out_off[v];
        pending[v].store(d, std::memory_order_relaxed);
        if (d == 0) heap.push_back({tail[v], v});
    }
    std::make_heap(heap.begin(), heap.end());
    std::vector<Lane> saved(n);          // state of vertices evicted mid-computation
    std::vector<std::uint8_t> has_saved(n, 0);
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<std::size_t> heap_size{heap.size()};
    std::atomic<std::uint64_t> heap_top{heap.empty() ? 0 : heap.front().first};
    std::atomic<int> sleepers{0};
    std::atomic<std::uint32_t> done{0};
    std::atomic<std::int64_t> remaining{(std::int64_t)total};
    std::atomic<int> lat_count{0};
    std::vector<std::atomic<std::uint64_t>> pub(T); // per worker: max remaining tail of its lanes
    std::vector<std::atomic<int>> hold(T);          // >0: an SMT sibling asked this worker to pause
    for (unsigned w = 0; w < T; ++w) { pub[w].store(0); hold[w].store(0); }
    bool finished = false;

    auto worker = [&](unsigned w) {
        if (cpu_of[w] >= 0) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpu_of[w], &one);
            sched_setaffinity(0, sizeof one, &one);
        }
        Lane sl[NOAVX_LANES > SCALAR_LANES ? NOAVX_LANES : SCALAR_LANES]; // scalar lanes
        Lane vl[4 * VMAX + 4];                                             // vector lanes (+pad)
        int ns = 0, nv = 0;
        bool lat = false, sib_held = false;
        std::vector<std::uint32_t> ready;
        std::vector<std::uint32_t> got;
        std::vector<Lane> evict;
        std::vector<std::pair<std::uint64_t, std::uint32_t>> local; // max-heap by tail
        auto rem_tail = [&](const Lane &l) { return tail[l.v] - l.round; };
        auto unlock_preds = [&](std::uint32_t v) {
            for (auto e = g.in_off[v]; e < g.in_off[v + 1]; ++e) {
                auto u = g.in_from[e];
                if (pending[u].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    if (g.cost[u] < LIGHT) { local.push_back({tail[u], u}); std::push_heap(local.begin(), local.end()); }
                    else ready.push_back(u);
                }
            }
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
                std::lock_guard lk(mu);
                finished = true;
                cv.notify_all();
            }
        };
        auto start_lane = [&](std::uint32_t v) {
            Lane &l = (ns < scap) ? sl[ns++] : vl[nv++];
            if (has_saved[v]) { l = saved[v]; has_saved[v] = 0; return; }
            std::uint32_t level = 0;
            std::uint64_t x = g.seed[v] ^ ((std::uint64_t(v) + 1) * GOLDEN);
            for (auto e = g.out_off[v]; e < g.out_off[v + 1]; ++e) {
                auto s = g.out_to[e];
                level = std::max(level, state.level[s] + 1);
                x ^= state.hash[s];
            }
            l = Lane{x, v, level, 0, g.cost[v]};
        };
        auto finish = [&](Lane &l) {
            state.level[l.v] = l.level;
            state.hash[l.v] = l.x;
            remaining.fetch_sub(l.cost, std::memory_order_relaxed);
            unlock_preds(l.v);
        };
        auto set_heap_top = [&] { heap_top.store(heap.empty() ? 0 : heap.front().first, std::memory_order_relaxed); };
        // move lanes in `evict` (and pending ready/local vertices) to the global heap
        auto publish_evicted = [&] {
            int wake;
            {
                std::lock_guard lk(mu);
                for (auto &l : evict) {
                    saved[l.v] = l;
                    has_saved[l.v] = 1;
                    heap.push_back({rem_tail(l), l.v});
                    std::push_heap(heap.begin(), heap.end());
                }
                for (auto u : ready) {
                    heap.push_back({tail[u], u});
                    std::push_heap(heap.begin(), heap.end());
                }
                ready.clear();
                heap_size.store(heap.size(), std::memory_order_relaxed);
                set_heap_top();
                wake = std::min<int>(heap.size(), sleepers.load(std::memory_order_relaxed));
            }
            evict.clear();
            for (int i = 0; i < wake; ++i) cv.notify_one();
        };
        auto release_sibling = [&] {
            if (sib_held) { hold[sibling[w]].fetch_sub(1, std::memory_order_relaxed); sib_held = false; }
        };
        auto leave_lat = [&] {
            if (lat) { lat = false; lat_count.fetch_sub(1, std::memory_order_relaxed); }
            release_sibling();
        };
        auto try_enter_lat = [&] {
            if (lat) return true;
            int c = lat_count.load(std::memory_order_relaxed);
            while (c < LAT_MAX)
                if (lat_count.compare_exchange_weak(c, c + 1, std::memory_order_relaxed)) { lat = true; return true; }
            return false;
        };

        for (;;) {
            // an SMT sibling runs the critical chain: hand everything back and stay idle meanwhile
            if (!lat && hold[w].load(std::memory_order_relaxed) > 0) {
                for (int i = 0; i < ns; ++i) evict.push_back(sl[i]);
                for (int i = 0; i < nv; ++i) evict.push_back(vl[i]);
                ns = nv = 0;
                while (!local.empty()) { ready.push_back(local.back().second); local.pop_back(); }
                publish_evicted();
                pub[w].store(0, std::memory_order_relaxed);
                while (hold[w].load(std::memory_order_relaxed) > 0 && done.load(std::memory_order_relaxed) < n)
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                if (done.load(std::memory_order_relaxed) >= n) break;
                continue;
            }
            const int capw = lat ? LAT_LANES : cap;
            // run light vertices inline; share surplus with sleeping workers
            while (!local.empty()) {
                if (ns + nv > 0) {
                    while (!local.empty()) {
                        std::pop_heap(local.begin(), local.end());
                        auto u = local.back().second;
                        local.pop_back();
                        if (ns + nv < capw) start_lane(u);
                        else ready.push_back(u);
                    }
                    break;
                }
                if (local.size() > 1 && sleepers.load(std::memory_order_relaxed) > 0) {
                    std::size_t give = local.size() / 2;
                    for (std::size_t i = 0; i < give; ++i) {
                        std::pop_heap(local.begin(), local.end());
                        ready.push_back(local.back().second);
                        local.pop_back();
                    }
                    break;
                }
                std::pop_heap(local.begin(), local.end());
                auto u = local.back().second;
                local.pop_back();
                evaluate_vertex(g, state, u);
                remaining.fetch_sub(g.cost[u], std::memory_order_relaxed);
                unlock_preds(u);
                if (!ready.empty()) break;
            }
            // refill lanes / publish ready vertices
            if (!ready.empty() ||
                (ns + nv < capw && heap_size.load(std::memory_order_relaxed) >
                                       (ns + nv == 0 ? 0u : (std::size_t)sleepers.load(std::memory_order_relaxed)))) {
                got.clear();
                int wake = 0;
                bool quit = false;
                {
                    std::unique_lock lk(mu);
                    for (auto u : ready) {
                        heap.push_back({tail[u], u});
                        std::push_heap(heap.begin(), heap.end());
                    }
                    ready.clear();
                    for (;;) {
                        if (!local.empty()) break;
                        if (ns + nv == 0 && heap.empty()) {
                            if (finished) { quit = true; break; }
                            pub[w].store(0, std::memory_order_relaxed);
                            leave_lat();
                            sleepers.fetch_add(1, std::memory_order_relaxed);
                            cv.wait(lk, [&] { return finished || !heap.empty(); });
                            sleepers.fetch_sub(1, std::memory_order_relaxed);
                            if (heap.empty()) { quit = true; break; }
                        }
                        int slp = sleepers.load(std::memory_order_relaxed);
                        const int cw = lat ? LAT_LANES : cap;
                        while (ns + nv + (int)got.size() < cw && !heap.empty() &&
                               (ns + nv + (int)got.size() == 0 || (int)heap.size() > slp)) {
                            std::pop_heap(heap.begin(), heap.end());
                            got.push_back(heap.back().second);
                            heap.pop_back();
                        }
                        break;
                    }
                    heap_size.store(heap.size(), std::memory_order_relaxed);
                    set_heap_top();
                    wake = std::min<int>(heap.size(), sleepers.load(std::memory_order_relaxed));
                }
                if (quit) break;
                for (int i = 0; i < wake; ++i) cv.notify_one();
                for (auto v : got) {
                    if (g.cost[v] < LIGHT && !has_saved[v]) { local.push_back({tail[v], v}); std::push_heap(local.begin(), local.end()); }
                    else start_lane(v);
                }
                if (ns + nv == 0) continue;
            } else if (ns + nv == 0) {
                std::unique_lock lk(mu);
                if (heap.empty()) {
                    if (finished) break;
                    pub[w].store(0, std::memory_order_relaxed);
                    leave_lat();
                    sleepers.fetch_add(1, std::memory_order_relaxed);
                    cv.wait(lk, [&] { return finished || !heap.empty(); });
                    sleepers.fetch_sub(1, std::memory_order_relaxed);
                }
                continue;
            }
            // retire finished lanes (also zero-cost ones)
            bool any = false;
            for (int i = ns - 1; i >= 0; --i)
                if (sl[i].round == sl[i].cost) { Lane l = sl[i]; sl[i] = sl[--ns]; finish(l); any = true; }
            for (int i = nv - 1; i >= 0; --i)
                if (vl[i].round == vl[i].cost) { Lane l = vl[i]; vl[i] = vl[--nv]; finish(l); any = true; }
            if (any || ns + nv == 0) continue;

            // order lanes by remaining tail; the most critical ones run in the scalar slots
            Lane all[NOAVX_LANES + 4 * VMAX + 4];
            int k = 0;
            for (int i = 0; i < ns; ++i) all[k++] = sl[i];
            for (int i = 0; i < nv; ++i) all[k++] = vl[i];
            std::sort(all, all + k, [&](const Lane &a, const Lane &b) { return rem_tail(a) > rem_tail(b); });
            if (dyn) {
                // critical-chain isolation: if this worker holds the globally most critical chain and the
                // critical path would bind under the throughput configuration, run only that chain (with
                // the SMT sibling paused) and give all other lanes back to the global queue.
                std::uint64_t mine = rem_tail(all[0]);
                pub[w].store(mine, std::memory_order_relaxed);
                std::uint64_t gmax = heap_top.load(std::memory_order_relaxed);
                for (unsigned o = 0; o < T; ++o) gmax = std::max(gmax, pub[o].load(std::memory_order_relaxed));
                double rem = (double)std::max<std::int64_t>(remaining.load(std::memory_order_relaxed), 1);
                bool critical = mine * 100 >= gmax * CRIT_PCT;
                double ratio = (double)gmax * STEP_TP / (rem * AGG_TP);
                bool want = critical && (lat ? ratio > 0.8 : ratio > 1.0);
                if (want && try_enter_lat()) {
                    if (k > LAT_LANES) {
                        for (int i = LAT_LANES; i < k; ++i) evict.push_back(all[i]);
                        k = LAT_LANES;
                        publish_evicted();
                    }
                    if (!sib_held && sibling[w] >= 0) { hold[sibling[w]].fetch_add(1, std::memory_order_relaxed); sib_held = true; }
                } else if (lat) {
                    leave_lat();
                }
            }
            const int top = std::min(k, scap);
            ns = top;
            nv = k - top;
            for (int i = 0; i < ns; ++i) sl[i] = all[i];
            for (int i = 0; i < nv; ++i) vl[i] = all[top + i];

            std::uint32_t steps = std::numeric_limits<std::uint32_t>::max();
            for (int i = 0; i < ns; ++i) steps = std::min(steps, sl[i].cost - sl[i].round);
            for (int i = 0; i < nv; ++i) steps = std::min(steps, vl[i].cost - vl[i].round);
            if (ns + nv < capw || !local.empty()) steps = std::min<std::uint32_t>(steps, CHUNK);
            if (dyn) steps = std::min<std::uint32_t>(steps, RECHECK);
            if (nv == 0) run_scalar_k(sl, ns, steps);
            else run_mixed_sv(sl, ns, vl, (nv + 3) / 4, steps);
        }
        pub[w].store(0, std::memory_order_relaxed);
        leave_lat();
    };
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < T; ++i) threads.emplace_back(worker, i);
    worker(0);
    for (auto &t : threads) t.join();
}

int main() { return run_reference(solve); }
