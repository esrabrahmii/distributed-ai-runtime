// examples/02_mlp_graph.cc — same MLP as 01, but built as a Graph and run by
// the Executor. Demonstrates the lazy / graph-based path.
//
// In week 3 we'll swap Executor for ParallelExecutor; in week 7+ for JitExecutor.
// The user-facing graph code does not change.
#include <chrono>
#include <iostream>

#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/tensor.h"

int main() {
    using airt::Executor;
    using airt::Graph;
    using airt::Tensor;
    using clock_t = std::chrono::high_resolution_clock;

    constexpr size_t batch = 32;
    constexpr size_t in_dim = 784;
    constexpr size_t hidden = 256;
    constexpr size_t out_dim = 10;

    // ─── Build the graph ──────────────────────────────────────────────────
    Graph g;
    auto x  = g.input({batch, in_dim},  "x");
    auto W1 = g.input({in_dim, hidden}, "W1");
    auto b1 = g.input({batch, hidden},  "b1");
    auto W2 = g.input({hidden, out_dim}, "W2");
    auto b2 = g.input({batch, out_dim},  "b2");

    auto h = g.matmul(x, W1);
    h      = g.add(h, b1);
    h      = g.relu(h);
    auto y = g.matmul(h, W2);
    y      = g.add(y, b2);

    std::cout << g.str() << "\n";

    // ─── Bind real tensors and execute ────────────────────────────────────
    auto tx  = Tensor<float>::random({batch, in_dim}, -0.5f, 0.5f, 7);
    auto tW1 = Tensor<float>::random({in_dim, hidden}, -0.1f, 0.1f, 11);
    auto tb1 = Tensor<float>::full({batch, hidden}, 0.01f);
    auto tW2 = Tensor<float>::random({hidden, out_dim}, -0.1f, 0.1f, 13);
    auto tb2 = Tensor<float>::full({batch, out_dim}, 0.0f);

    Executor exe;
    auto t0 = clock_t::now();
    auto out = exe.run(g, y, {
        {x, &tx}, {W1, &tW1}, {b1, &tb1}, {W2, &tW2}, {b2, &tb2}
    });
    auto t1 = clock_t::now();
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    std::cout << "── Graph execution result ─────────────────────\n";
    std::cout << "  output  : " << out.shape() << "\n";
    std::cout << "  forward : " << us << " µs (graph + executor overhead included)\n";
    std::cout << "  preview : " << out << "\n";
    return 0;
}
