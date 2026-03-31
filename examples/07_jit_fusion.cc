// examples/07_jit_fusion.cc — runtime IR generation + JIT compile + execution.
//
// Shows the LLVM IR for the fused linear+relu kernel, then runs the same
// 3-layer MLP graph through both the standard Executor and the JitExecutor
// and prints a latency comparison.
//
// What gets fused:
//   y1 = relu(x   @ W1 + b1)   ← fusion #1
//   y2 = relu(y1  @ W2 + b2)   ← fusion #2
//   y3 = matmul(y2, W3)        ← fallback (no relu, no fusion)
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/jit/kernels.h"
#include "airt/jit_executor.h"
#include "airt/tensor.h"

namespace {
using clk = std::chrono::high_resolution_clock;

template <typename Exec>
double median_us(Exec& exe, const airt::Graph& g, airt::TensorHandle out,
                 const airt::Executor::Bindings& b, int n_runs = 7) {
    std::vector<double> samples;
    samples.reserve(n_runs);
    for (int i = 0; i < n_runs; ++i) {
        auto t0 = clk::now();
        auto y = exe.run(g, out, b);
        (void)y;
        samples.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
}  // namespace

int main() {
    using airt::Graph;
    using airt::Tensor;

    constexpr size_t M = 64, K = 256, H = 256, O = 32;

    // ─── Show the kernel's LLVM IR (great demo artifact) ──────────────────
    std::cout << "── LLVM IR generated at runtime for the fused linear+relu ──\n";
    auto ir = airt::jit::linear_relu_ir("airt_linear_relu_v1");
    int line_count = 0;
    for (const char c : ir) if (c == '\n') ++line_count;
    std::cout << ir.substr(0, 800) << "  …\n";
    std::cout << "  (total: " << ir.size() << " bytes, " << line_count << " lines of IR)\n";

    // ─── Build a 3-layer MLP graph ────────────────────────────────────────
    Graph g;
    auto x  = g.input({M, K},  "x");
    auto W1 = g.input({K, H},  "W1");
    auto b1 = g.input({M, H},  "b1");
    auto h1 = g.relu(g.add(g.matmul(x, W1), b1));
    auto W2 = g.input({H, H},  "W2");
    auto b2 = g.input({M, H},  "b2");
    auto h2 = g.relu(g.add(g.matmul(h1, W2), b2));
    auto W3 = g.input({H, O},  "W3");
    auto y  = g.matmul(h2, W3);

    std::cout << "\n── Graph (" << g.num_nodes() << " nodes) ─────────────────\n" << g.str();

    auto tx  = Tensor<float>::random({M, K}, -0.5f, 0.5f, 1);
    auto tW1 = Tensor<float>::random({K, H}, -0.1f, 0.1f, 2);
    auto tb1 = Tensor<float>::full({M, H}, 0.01f);
    auto tW2 = Tensor<float>::random({H, H}, -0.1f, 0.1f, 3);
    auto tb2 = Tensor<float>::full({M, H}, 0.01f);
    auto tW3 = Tensor<float>::random({H, O}, -0.1f, 0.1f, 4);
    airt::Executor::Bindings binds{
        {x, &tx}, {W1, &tW1}, {b1, &tb1},
        {W2, &tW2}, {b2, &tb2}, {W3, &tW3}};

    airt::Executor   seq;
    airt::JitExecutor jit;

    // Correctness first
    auto eager_out = seq.run(g, y, binds);
    auto jit_out   = jit.run(g, y, binds);
    bool match = eager_out.equals(jit_out, 1e-3f);

    // Warm cache before timing
    (void)seq.run(g, y, binds);
    (void)jit.run(g, y, binds);

    double seq_us = median_us(seq, g, y, binds);
    double jit_us = median_us(jit, g, y, binds);

    std::cout << "\n── End-to-end correctness ────────────────────────────────\n";
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  Fusions detected   : " << jit.last_fusion_count()
              << "  (matmul + bias + relu collapsed into 1 kernel each)\n";
    std::cout << "  Output matches?    : " << (match ? "✓ YES (within 1e-3 tol)" : "✗ NO") << "\n";

    std::cout << "\n── Latency (median of 7 warm runs) ───────────────────────\n";
    std::cout << "  Eager (Eigen-NEON matmul + add + relu)   : "
              << std::setw(8) << seq_us << " µs\n";
    std::cout << "  Jit  (naive matmul fused via LLVM IR)    : "
              << std::setw(8) << jit_us << " µs\n";
    std::cout << "\n";
    std::cout << "  Note: Eigen's matmul uses hand-tuned NEON intrinsics + cache\n";
    std::cout << "  blocking and runs near the M4's peak f32 throughput. A naive\n";
    std::cout << "  triple-loop, even auto-vectorized by LLVM at -O3, can't match\n";
    std::cout << "  it on dense gemm. Production ML compilers (TVM, XLA, MLIR\n";
    std::cout << "  Linalg) likewise call out to vendor BLAS for matmul and use\n";
    std::cout << "  the JIT for *fusion* of cheap pre/post ops + custom shapes.\n";
    std::cout << "  This demo proves the JIT pipeline + fusion pattern matcher\n";
    std::cout << "  work end-to-end; swapping in a tuned matmul kernel is the\n";
    std::cout << "  next iteration's task.\n";
    return 0;
}
