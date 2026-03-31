// examples/03_parallel_branches.cc — multi-branch graph that actually has
// parallelism (an MLP chain doesn't).
//
// Architecture (think mini multi-head attention):
//
//             ┌──── matmul(X, W1) ───┐
//             │                      │
//   X ────────┼──── matmul(X, W2) ───┼──→ tree-add ──→ output
//             │                      │
//             ├──── matmul(X, W3) ───┤
//             │                      │
//             └──── matmul(X, W4) ───┘
//
// All four matmuls are independent and run on different threads. Sequential
// time ≈ 4×T_matmul; parallel time ≈ T_matmul (with 4+ workers).
#include <chrono>
#include <iomanip>
#include <iostream>

#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/parallel_executor.h"
#include "airt/tensor.h"

namespace {

template <typename Exec>
double run_once_us(Exec& exe, const airt::Graph& g, airt::TensorHandle out,
                   const airt::Executor::Bindings& b) {
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now();
    auto y = exe.run(g, out, b);
    auto t1 = clk::now();
    (void)y;
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

template <typename Exec>
double median_us(Exec& exe, const airt::Graph& g, airt::TensorHandle out,
                 const airt::Executor::Bindings& b, int n_runs = 7) {
    std::vector<double> v;
    v.reserve(n_runs);
    for (int i = 0; i < n_runs; ++i) v.push_back(run_once_us(exe, g, out, b));
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main() {
    using airt::Graph;
    using airt::Tensor;

    // Big enough that matmul dominates (so threading wins are visible)
    constexpr size_t M = 256;   // batch
    constexpr size_t K = 1024;  // input dim
    constexpr size_t N = 512;   // per-branch output

    Graph g;
    auto x  = g.input({M, K}, "x");
    auto W1 = g.input({K, N}, "W1");
    auto W2 = g.input({K, N}, "W2");
    auto W3 = g.input({K, N}, "W3");
    auto W4 = g.input({K, N}, "W4");

    auto y1 = g.matmul(x, W1);
    auto y2 = g.matmul(x, W2);
    auto y3 = g.matmul(x, W3);
    auto y4 = g.matmul(x, W4);
    auto out = g.add(g.add(y1, y2), g.add(y3, y4));

    auto tx  = Tensor<float>::random({M, K}, -0.5f, 0.5f, 7);
    auto tW1 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 11);
    auto tW2 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 13);
    auto tW3 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 17);
    auto tW4 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 19);
    airt::Executor::Bindings binds{
        {x, &tx}, {W1, &tW1}, {W2, &tW2}, {W3, &tW3}, {W4, &tW4}};

    std::cout << "── Multi-branch graph ─────────────────────────\n";
    std::cout << "  shapes  : X" << tx.shape() << " · 4× W" << tW1.shape() << "\n";
    std::cout << "  output  : " << g.node(out).output_shape << "\n";
    std::cout << "  nodes   : " << g.num_nodes() << " ("
              << "5 inputs + 4 matmul + 3 add)\n\n";

    airt::Executor seq;
    airt::ParallelExecutor par(/*num_workers=*/4);

    // Warm-up so we measure steady-state
    (void)seq.run(g, out, binds);
    (void)par.run(g, out, binds);

    double seq_us = median_us(seq, g, out, binds);
    double par_us = median_us(par, g, out, binds);
    double speedup = seq_us / par_us;

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "── Latency (median of 7 warm runs) ───────────\n";
    std::cout << "  Executor          : " << std::setw(8) << seq_us << " µs\n";
    std::cout << "  ParallelExecutor  : " << std::setw(8) << par_us << " µs"
              << "  (" << par.num_threads() << " workers)\n";
    std::cout << "  Speedup           : " << std::setw(8) << speedup << "×\n";
    return 0;
}
