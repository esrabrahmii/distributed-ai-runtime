// examples/04_checkpoint.cc — checkpoint a "model" to the KvStore, simulate a
// worker restart, reload the weights from disk (cold + mmap'd warm), and run
// the same graph forward pass.
//
// This is the substrate that week 5–7 (gRPC distributed execution) builds
// on: each worker stores hot tensors in a local KvStore so the coordinator
// can stream gradients/weights without re-shipping them every call.
#include <chrono>
#include <iomanip>
#include <iostream>

#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/kv_store.h"
#include "airt/tensor.h"

using airt::Graph;
using airt::KvStore;
using airt::Tensor;
using clk = std::chrono::high_resolution_clock;

static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

int main() {
    constexpr size_t M = 128, K = 1024, N = 512;
    const auto kv_root = std::filesystem::temp_directory_path() / "airt_checkpoint_demo";
    std::filesystem::remove_all(kv_root);

    // ─── 1. Build graph once ─────────────────────────────────────────────
    Graph g;
    auto x  = g.input({M, K}, "x");
    auto W1 = g.input({K, N}, "W1");
    auto b1 = g.input({M, N}, "b1");
    auto y = g.relu(g.add(g.matmul(x, W1), b1));
    std::cout << "── Graph ─────────────────────────────────────\n" << g.str() << "\n";

    // ─── 2. Generate weights, save to KvStore ────────────────────────────
    KvStore kv(kv_root);
    auto t0 = clk::now();
    auto tW1 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 11);
    auto tb1 = Tensor<float>::full({M, N}, 0.01f);
    auto tx  = Tensor<float>::random({M, K}, -0.5f, 0.5f, 7);
    auto gen_ms = ms_since(t0);

    t0 = clk::now();
    kv.put("model/v1/W1", tW1);
    kv.put("model/v1/b1", tb1);
    kv.put("model/v1/x",  tx);
    auto put_ms = ms_since(t0);

    std::cout << "── Checkpoint write ──────────────────────────\n";
    std::cout << "  generate weights : " << std::fixed << std::setprecision(1) << gen_ms << " ms\n";
    std::cout << "  put 3 entries    : " << put_ms << " ms\n";
    std::cout << "  store keys       : ";
    for (auto& k : kv.keys()) std::cout << k << " ";
    std::cout << "\n";
    std::cout << "  store size       : " << kv.size() << " entries on disk\n\n";

    // ─── 3. Simulate restart: discard tensors, reload via plain get ──────
    std::cout << "── Simulated worker restart ──────────────────\n";
    t0 = clk::now();
    auto rW1 = kv.get("model/v1/W1");
    auto rb1 = kv.get("model/v1/b1");
    auto rx  = kv.get("model/v1/x");
    auto load_cold_ms = ms_since(t0);

    airt::Executor exe;
    auto y_reload = exe.run(g, y, {{x, &rx}, {W1, &rW1}, {b1, &rb1}});
    std::cout << "  load (cold) + run forward : " << load_cold_ms << " ms\n";

#if AIRT_HAVE_MMAP
    // ─── 4. mmap fast-path: page-cache hot ───────────────────────────────
    t0 = clk::now();
    auto mW1 = kv.get_mapped("model/v1/W1").to_tensor();
    auto mb1 = kv.get_mapped("model/v1/b1").to_tensor();
    auto mx  = kv.get_mapped("model/v1/x").to_tensor();
    auto load_mmap_ms = ms_since(t0);
    auto y_mmap = exe.run(g, y, {{x, &mx}, {W1, &mW1}, {b1, &mb1}});
    std::cout << "  mmap + materialize        : " << load_mmap_ms << " ms\n";

    bool match = y_reload.equals(y_mmap, 1e-6f);
    std::cout << "  mmap output == cold output? " << (match ? "YES" : "NO") << "\n";
#endif

    std::cout << "\n";
    std::cout << "── Output ────────────────────────────────────\n";
    std::cout << "  shape   : " << y_reload.shape() << "\n";
    std::cout << "  preview : " << y_reload << "\n";

    std::filesystem::remove_all(kv_root);
    return 0;
}
