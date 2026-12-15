# emits run_ly<V> kernels for dag.cpp (Lane arrays, any step count)
import sys
sys.path.insert(0, 'probe/sk4')
from gen import vround
def run_ly(V):
    body = '\n            '.join(vround(V, 'b') + vround(V, 'c'))
    outs = ', '.join([f'[x{j}] "+v"(x{j})' for j in range(V)] + [f'[b{j}] "+v"(b{j})' for j in range(V)] + [f'[t{j}] "=&v"(t{j})' for j in range(V)] + [f'[c{j}] "=&v"(c{j})' for j in range(V)])
    decl = ', '.join([f'x{j} = _mm256_load_si256((const __m256i *)(tx + {4 * j}))' for j in range(V)] + [f'b{j} = _mm256_load_si256((const __m256i *)(tb + {4 * j}))' for j in range(V)] + [f't{j}' for j in range(V)] + [f'c{j}' for j in range(V)])
    odd = ' '.join(f'x{j} = vmixq(_mm256_add_epi64(x{j}, b{j}));' for j in range(V))
    st = ' '.join(f'_mm256_store_si256((__m256i *)(tx + {4 * j}), x{j});' for j in range(V))
    return f'''__attribute__((target("avx512f,avx512dq,avx512vl"))) static void run_ly{V}(Lane *VL, std::uint32_t steps) {{
    alignas(32) std::uint64_t tx[{4 * V}], tb[{4 * V}];
    for (int k = 0; k < {4 * V}; ++k) {{ tx[k] = VL[k].x; tb[k] = GOLDEN + VL[k].round; }}
    __m256i {decl};
    const __m256i m1 = _mm256_set1_epi64x(0xBF58476D1CE4E5B9ULL), m2 = _mm256_set1_epi64x(0x94D049BB133111EBULL), one = _mm256_set1_epi64x(1), two = _mm256_set1_epi64x(2);
    for (std::uint32_t r = steps / 2; r; --r)
        asm volatile(
            {body}
            : {outs}
            : [m1] "v"(m1), [m2] "v"(m2), [one] "v"(one), [two] "v"(two));
    if (steps & 1) {{ {odd} }}
    {st}
    for (int k = 0; k < {4 * V}; ++k) {{ VL[k].x = tx[k]; VL[k].round += steps; }}
}}
'''
out = open(sys.argv[1], 'w')
out.write('''// ---- v68: lockstep ymm kernels (inline asm: op j of every vector adjacent, fixed order) ----
// Judge sk4 (Testing 88), ns/round with the SMT sibling busy on a scalar chain: LY2 2.549-2.555 vs 2.653-2.663 for
// the compiler-scheduled run_mixedq<0, 2> (GCC software-pipelines the two chains out of phase); LY2|S2 2.58-2.61 vs
// 2.70; LY2|LY2 3.18 vs 3.30. Alone (sibling idle) all shapes are equal (Y2 2.68), Z1u2 2.60.
static bool g_ly = true;
''')
for V in (1, 2): out.write(run_ly(V))
