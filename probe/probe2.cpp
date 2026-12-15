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

// ---------- Parallel scheduler ----------
// * pending[v] = out-degree; the thread whose fetch_sub brings it to 0 owns v (acq_rel gives
//   visibility of all successor level/hash writes).
// * Ready heavy vertices go to a global max-heap keyed by tail[v] (longest cost path from v
//   through its predecessors) so the critical path starts first.
// * Each worker interleaves up to LANES independent mix chains (the mix chain is latency-bound,
//   interleaving gives ~4x throughput per core).
// * Light vertices (cost < LIGHT) are evaluated inline by the thread that unlocked them when it
//   has no running lanes; otherwise they are placed into free lanes or published. v2 + light vertices executed inline from a thread-local stack ----------
#ifndef LANES_CP
#define LANES_CP 4
#endif
#ifndef SLACK
#define SLACK 4
#endif
#ifndef LANES
#define LANES 8
#endif
#ifndef LIGHT
#define LIGHT 256
#endif
#ifndef INLINE_BUDGET
#define INLINE_BUDGET 4096
#endif
#ifndef CHUNK
#define CHUNK 4096
#endif

static int g_force_threads = 0, g_force_cap = 0;
static unsigned worker_count() {
    if (g_force_threads) return g_force_threads;
    if (const char *s = std::getenv("DAG_THREADS")) {
        int t = std::atoi(s);
        if (t > 0) return t;
    }
    unsigned c = 0;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) c = CPU_COUNT(&set);
    if (c == 0) c = std::thread::hardware_concurrency();
    if (c == 0) c = 12;
    // respect a cgroup v2 CPU quota (e.g. container limited to 12 CPUs on a larger host)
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
    return c;
}

struct Lane {
    std::uint64_t x;
    std::uint32_t v, level, round, cost;
};

template <int N>
static inline void run_kernel(Lane *L, std::uint32_t steps) {
    std::uint64_t x[N], b[N];
    for (int i = 0; i < N; ++i) { x[i] = L[i].x; b[i] = GOLDEN + L[i].round; }
    for (std::uint32_t r = 0; r < steps; ++r) {
#pragma GCC unroll 8
        for (int i = 0; i < N; ++i) x[i] = mix(x[i] + b[i] + r);
    }
    for (int i = 0; i < N; ++i) { L[i].x = x[i]; L[i].round += steps; }
}

static inline void run_lanes(Lane *L, int k, std::uint32_t steps) {
    switch (k) {
    case 1: run_kernel<1>(L, steps); break;
    case 2: run_kernel<2>(L, steps); break;
    case 3: run_kernel<3>(L, steps); break;
    case 4: run_kernel<4>(L, steps); break;
#if LANES > 4
    case 5: run_kernel<5>(L, steps); break;
    case 6: run_kernel<6>(L, steps); break;
#endif
#if LANES > 6
    case 7: run_kernel<7>(L, steps); break;
    case 8: run_kernel<8>(L, steps); break;
#endif
    }
}

void solve(const Graph &g, State &state) {
    const std::uint32_t n = g.n;
    std::vector<std::uint64_t> tail(n);
    for (std::uint32_t v = 0; v < n; ++v) {
        std::uint64_t b = 0;
        for (auto e = g.in_off[v]; e < g.in_off[v + 1]; ++e) b = std::max(b, tail[g.in_from[e]]);
        tail[v] = b + g.cost[v] + 64;
    }
    // Lane cap: with lots of parallel slack the run is throughput-bound -> more interleaved lanes;
    // when the critical path dominates, fewer lanes keep the critical chain at full speed.
    const unsigned T = worker_count();
    std::uint64_t total = 0, cp = 0;
    for (std::uint32_t v = 0; v < n; ++v) { total += g.cost[v]; cp = std::max(cp, tail[v]); }
    const int cap = g_force_cap ? g_force_cap : ((cp * T * SLACK <= total) ? LANES : LANES_CP);
    std::vector<std::atomic<std::uint32_t>> pending(n);
    using Item = std::pair<std::uint64_t, std::uint32_t>;
    std::vector<Item> heap;
    for (std::uint32_t v = 0; v < n; ++v) {
        std::uint32_t d = g.out_off[v + 1] - g.out_off[v];
        pending[v].store(d, std::memory_order_relaxed);
        if (d == 0) heap.push_back({tail[v], v});
    }
    std::make_heap(heap.begin(), heap.end());
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<std::size_t> heap_size{heap.size()};
    std::atomic<int> sleepers{0};
    std::atomic<std::uint32_t> done{0};
    bool finished = false;

    auto worker = [&] {
        Lane lanes[8];
        int active = 0;
        std::vector<std::uint32_t> ready;
        std::vector<std::uint32_t> got;
        std::vector<std::pair<std::uint64_t, std::uint32_t>> local; // max-heap by tail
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
            Lane &l = lanes[active++];
            std::uint32_t level = 0;
            std::uint64_t x = g.seed[v] ^ ((std::uint64_t(v) + 1) * GOLDEN);
            for (auto e = g.out_off[v]; e < g.out_off[v + 1]; ++e) {
                auto s = g.out_to[e];
                level = std::max(level, state.level[s] + 1);
                x ^= state.hash[s];
            }
            l = Lane{x, v, level, 0, g.cost[v]};
        };
        auto finish_lane = [&](int i) {
            Lane &l = lanes[i];
            std::uint32_t v = l.v;
            state.level[v] = l.level;
            state.hash[v] = l.x;
            lanes[i] = lanes[--active];
            unlock_preds(v);
        };
        for (;;) {
            // run light vertices inline; share surplus with sleeping workers
            std::uint64_t budget = 0;
            while (!local.empty()) {
                if (active > 0) {
                    // lanes are running: never stall them with inline work.
                    // put light vertices into free lanes, publish the rest.
                    while (!local.empty()) {
                        std::pop_heap(local.begin(), local.end());
                        auto u = local.back().second;
                        local.pop_back();
                        if (active < cap) start_lane(u);
                        else ready.push_back(u);
                    }
                    break;
                }
                if (local.size() > 1 && sleepers.load(std::memory_order_relaxed) > 0) {
                    // hand the highest-priority half to the global queue so sleeping workers start them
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
                budget += g.cost[u] + 32 + (g.out_off[u + 1] - g.out_off[u]) + (g.in_off[u + 1] - g.in_off[u]);
                evaluate_vertex(g, state, u);
                unlock_preds(u);
                if (!ready.empty()) break; // a heavy vertex became ready: publish/start it now
            }
            // refill lanes / publish ready vertices
            if (!ready.empty() ||
                (active < cap && heap_size.load(std::memory_order_relaxed) >
                                       (active == 0 ? 0u : (std::size_t)sleepers.load(std::memory_order_relaxed)))) {
                got.clear();
                int wake = 0;
                {
                    std::unique_lock lk(mu);
                    for (auto u : ready) {
                        heap.push_back({tail[u], u});
                        std::push_heap(heap.begin(), heap.end());
                    }
                    ready.clear();
                    for (;;) {
                        if (!local.empty()) break; // keep running own light work; just publish
                        if (active == 0 && heap.empty()) {
                            if (finished) return;
                            sleepers.fetch_add(1, std::memory_order_relaxed);
                            cv.wait(lk, [&] { return finished || !heap.empty(); });
                            sleepers.fetch_sub(1, std::memory_order_relaxed);
                            if (heap.empty()) return;
                        }
                        int take = 0;
                        int sl = sleepers.load(std::memory_order_relaxed);
                        while (active + (int)got.size() < cap && !heap.empty() &&
                               (active + (int)got.size() == 0 || (int)heap.size() > sl)) {
                            std::pop_heap(heap.begin(), heap.end());
                            got.push_back(heap.back().second);
                            heap.pop_back();
                            ++take;
                        }
                        break;
                    }
                    heap_size.store(heap.size(), std::memory_order_relaxed);
                    wake = std::min<int>(heap.size(), sleepers.load(std::memory_order_relaxed));
                }
                for (int i = 0; i < wake; ++i) cv.notify_one();
                for (auto v : got) {
                    if (g.cost[v] < LIGHT) { local.push_back({tail[v], v}); std::push_heap(local.begin(), local.end()); }
                    else start_lane(v);
                }
                if (active == 0) continue;
            } else if (active == 0) {
                std::unique_lock lk(mu);
                if (heap.empty()) {
                    if (finished) return;
                    sleepers.fetch_add(1, std::memory_order_relaxed);
                    cv.wait(lk, [&] { return finished || !heap.empty(); });
                    sleepers.fetch_sub(1, std::memory_order_relaxed);
                }
                continue;
            }
            // zero-cost lanes finish immediately
            bool any = false;
            for (int i = active - 1; i >= 0; --i)
                if (lanes[i].round == lanes[i].cost) { finish_lane(i); any = true; }
            if (any || active == 0) continue;
            std::uint32_t steps = std::numeric_limits<std::uint32_t>::max();
            for (int i = 0; i < active; ++i) steps = std::min(steps, lanes[i].cost - lanes[i].round);
            if (active < cap || !local.empty()) steps = std::min<std::uint32_t>(steps, CHUNK);
            run_lanes(lanes, active, steps);
        }
    };
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < T; ++i) threads.emplace_back(worker);
    worker();
    for (auto &t : threads) t.join();
}

#include <chrono>
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
template<int N> __attribute__((noinline)) std::uint64_t kr(std::uint32_t steps, std::uint64_t s){std::uint64_t x[N],b[N];for(int i=0;i<N;i++){x[i]=s+i*12345;b[i]=GOLDEN+i*7;}
 for(std::uint32_t r=0;r<steps;r++){
#pragma GCC unroll 8
  for(int i=0;i<N;i++)x[i]=mix(x[i]+b[i]+r);}
 std::uint64_t o=0;for(int i=0;i<N;i++)o^=x[i];return o;}
std::atomic<std::uint64_t> sinkv;
int main() {
    double t0 = now();
    auto g = read_graph();
    double t1 = now();
    std::uint64_t total = 0; for (auto c : g.cost) total += c;
    std::printf("read %.3f s  n=%u m=%zu total=%llu\n", t1 - t0, g.n, g.out_to.size(), (unsigned long long)total);
    // peak kernel throughput, ~1 s each
    for (int T : {6, 12}) for (int k : {4, 6, 8}) {
        std::uint32_t s = (std::uint32_t)(8.0e9 / (T * k) * 0.117 * T / 1.0 / 1.0 > 4e9 ? 4e9 : 6.0e8 / k);
        std::vector<std::thread> th; double a = now();
        for (int t = 0; t < T; ++t) th.emplace_back([&, t] { std::uint64_t r = k==4?kr<4>(s,t+1):k==6?kr<6>(s,t+1):kr<8>(s,t+1); sinkv ^= r; });
        for (auto &x : th) x.join();
        double b = now();
        std::printf("peak T=%2d K=%d  %.4f ns/round aggregate (%.2fs)\n", T, k, (b - a) * 1e9 / ((double)T * k * s), b - a);
    }
    int cfg[][2] = {{12,4},{12,5},{12,6},{12,8},{6,4},{6,6},{6,8},{0,0}};
    for (auto &c : cfg) {
        g_force_threads = c[0]; g_force_cap = c[1];
        State st(g.n);
        double a = now();
        solve(g, st);
        double b = now();
        std::uint32_t longest = 0; std::uint64_t checksum = 0;
        for (std::uint32_t v = 0; v < g.n; ++v) { longest = std::max(longest, st.level[v]); checksum += mix(st.hash[v] + std::uint64_t(v) + 1); }
        std::printf("solve T=%2d cap=%d  %.3f s  -> %.4f ns/round  [%u %llu]\n", c[0], c[1], b - a, (b - a) * 1e9 / (double)total, longest, (unsigned long long)checksum);
    }
    return 0;
}

