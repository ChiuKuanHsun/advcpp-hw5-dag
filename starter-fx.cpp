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

void solve(const Graph &g, State &state) {
    // Replace this scheduler with your parallel implementation; helpers are allowed.
    // Graph and State use 0-based vertices. g.out_* lists successors; g.in_* lists predecessors.
    // Evaluate each vertex exactly once, after all successor writes are synchronized.
    // Join every worker before returning; the caller then computes the final checksum.
    for (std::uint32_t v = g.n; v-- > 0;)
        evaluate_vertex(g, state, v);
}

int main() { return run_reference(solve); }
