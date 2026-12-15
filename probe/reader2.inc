// ---- fast input v2: one thread team, token-count pass, direct parse into final arrays
#include <barrier>
static Graph fast_read_graph2() {
    const char *p = nullptr, *e = nullptr;
    std::vector<char> buf;
    struct stat st;
    if (fstat(0, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        void *mp = mmap(nullptr, (std::size_t)st.st_size, PROT_READ, MAP_PRIVATE | READER_MAP_FLAGS, 0, 0);
        if (mp != MAP_FAILED) { p = (const char *)mp; e = p + st.st_size; }
    }
    if (!p) {
        std::size_t len = 0;
        buf.resize(1 << 24);
        for (;;) {
            if (len == buf.size()) buf.resize(buf.size() * 2);
            ssize_t r = ::read(0, buf.data() + len, buf.size() - len);
            if (r <= 0) break;
            len += (std::size_t)r;
        }
        p = buf.data(); e = p + len;
    }
    auto rd = [&]() -> std::uint64_t {
        while (p < e && (unsigned)(*p - '0') > 9u) ++p;
        if (p == e) throw std::runtime_error("Unexpected end of input");
        std::uint64_t v = 0;
        while (p < e && (unsigned)(*p - '0') <= 9u) v = v * 10 + (std::uint64_t)(*p++ - '0');
        return v;
    };
    std::uint64_t n64 = rd(), m64 = rd();
    if (n64 == 0 || n64 > 200000 || m64 > 2000000) throw std::runtime_error("Invalid graph header");
    const std::uint32_t n = (std::uint32_t)n64, m = (std::uint32_t)m64;
    Graph g{n, std::vector<std::uint64_t>(n), std::vector<std::uint32_t>(n),
            std::vector<std::uint32_t>(n + 1), std::vector<std::uint32_t>(m),
            std::vector<std::uint32_t>(n + 1), std::vector<std::uint32_t>(m)};
    unsigned T = std::thread::hardware_concurrency();
    T = std::clamp(T, 1u, 16u);
    if (e - p < (1 << 20)) T = 1;
    std::vector<const char *> bnd(T + 1);
    bnd[0] = p; bnd[T] = e;
    for (unsigned i = 1; i < T; ++i) {
        const char *q = p + (std::size_t)(e - p) * i / T;
        if (q < bnd[i - 1]) q = bnd[i - 1];
        while (q < e && (unsigned)(*q - '0') <= 9u) ++q;
        bnd[i] = q;
    }
    std::unique_ptr<std::uint32_t[]> ef(new std::uint32_t[m ? m : 1]), et(new std::uint32_t[m ? m : 1]);
    std::vector<std::size_t> cnt(T + 1, 0);
    const std::size_t need = 2 * (std::size_t)n + 2 * (std::size_t)m;
    std::vector<std::uint32_t> oc, ic;
    std::atomic<bool> bad{false}, shortin{false};
    auto after_count = [&]() noexcept {
        std::size_t s = 0;
        for (unsigned i = 0; i < T; ++i) { std::size_t c = cnt[i]; cnt[i] = s; s += c; }
        cnt[T] = s;
        if (s < need) shortin = true;
    };
    auto after_parse = [&]() noexcept {
        for (std::uint32_t v = 1; v <= n; ++v) { g.out_off[v] += g.out_off[v - 1]; g.in_off[v] += g.in_off[v - 1]; }
        oc.assign(g.out_off.begin(), g.out_off.end() - 1);
        ic.assign(g.in_off.begin(), g.in_off.end() - 1);
    };
    std::barrier b1((std::ptrdiff_t)T, after_count);
    std::barrier b2((std::ptrdiff_t)T, after_parse);
    const std::size_t two_n = 2 * (std::size_t)n;
    auto work = [&](unsigned i) {
        // pass 1: count numbers in my chunk
        {
            const char *q = bnd[i], *qe = bnd[i + 1];
            std::size_t c = 0;
            bool in = false;
            for (; q < qe; ++q) {
                bool d = (unsigned)(*q - '0') <= 9u;
                c += d & !in;
                in = d;
            }
            cnt[i] = c;
        }
        b1.arrive_and_wait();
        if (!shortin.load(std::memory_order_relaxed)) {
            // pass 2: parse straight into the destination arrays; count degrees
            const char *q = bnd[i], *qe = bnd[i + 1];
            std::size_t G = cnt[i];
            bool lbad = false;
            for (;;) {
                while (q < qe && (unsigned)(*q - '0') > 9u) ++q;
                if (q >= qe || G >= need) break;
                std::uint64_t v = 0;
                while (q < qe && (unsigned)(*q - '0') <= 9u) v = v * 10 + (std::uint64_t)(*q++ - '0');
                if (G < two_n) {
                    if (G & 1) { lbad |= v > 100000000; g.cost[G >> 1] = (std::uint32_t)v; }
                    else g.seed[G >> 1] = v;
                } else {
                    const std::size_t E = (G - two_n) >> 1;
                    if (v == 0 || v > n) { lbad = true; v = 1; }
                    const std::uint32_t x = (std::uint32_t)(v - 1);
                    if (G & 1) { et[E] = x; __atomic_fetch_add(&g.in_off[x + 1], 1u, __ATOMIC_RELAXED); }
                    else { ef[E] = x; __atomic_fetch_add(&g.out_off[x + 1], 1u, __ATOMIC_RELAXED); }
                }
                ++G;
            }
            if (lbad) bad = true;
        }
        b2.arrive_and_wait();
        if (shortin.load(std::memory_order_relaxed) || bad.load(std::memory_order_relaxed)) return;
        // pass 3: scatter
        const std::uint32_t lo = (std::uint64_t)m * i / T, hi = (std::uint64_t)m * (i + 1) / T;
        bool lbad = false;
        for (std::uint32_t k = lo; k < hi; ++k) {
            const std::uint32_t a = ef[k], c = et[k];
            lbad |= a >= c;
            g.out_to[__atomic_fetch_add(&oc[a], 1u, __ATOMIC_RELAXED)] = c;
            g.in_from[__atomic_fetch_add(&ic[c], 1u, __ATOMIC_RELAXED)] = a;
        }
        if (lbad) bad = true;
    };
    {
        std::vector<std::thread> th;
        for (unsigned i = 1; i < T; ++i) th.emplace_back(work, i);
        work(0u);
        for (auto &t : th) t.join();
    }
    if (shortin) throw std::runtime_error("Unexpected end of input");
    if (bad) throw std::runtime_error("Invalid vertex seed, cost or edge");
    return g;
}
