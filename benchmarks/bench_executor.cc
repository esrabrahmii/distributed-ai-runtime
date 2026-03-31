// benchmarks/bench_executor.cc — Sequential vs Parallel executor on
// branchy graphs. The "width" parameter sweeps how many independent matmul
// branches feed into the final tree-add.
#include <benchmark/benchmark.h>
#include <vector>

#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/parallel_executor.h"
#include "airt/tensor.h"

namespace {

struct BranchyGraph {
    airt::Graph g;
    airt::TensorHandle x;
    std::vector<airt::TensorHandle> Ws;
    airt::TensorHandle out;
};

BranchyGraph make_graph(size_t branches, size_t M, size_t K, size_t N) {
    BranchyGraph bg;
    bg.x = bg.g.input({M, K});
    std::vector<airt::TensorHandle> ys;
    for (size_t i = 0; i < branches; ++i) {
        auto w = bg.g.input({K, N});
        bg.Ws.push_back(w);
        ys.push_back(bg.g.matmul(bg.x, w));
    }
    // tree-add the branches
    while (ys.size() > 1) {
        std::vector<airt::TensorHandle> next;
        for (size_t i = 0; i + 1 < ys.size(); i += 2) next.push_back(bg.g.add(ys[i], ys[i + 1]));
        if (ys.size() % 2 == 1) next.push_back(ys.back());
        ys = std::move(next);
    }
    bg.out = ys[0];
    return bg;
}

void make_bindings(const BranchyGraph& bg,
                   airt::Tensor<float>& tx,
                   std::vector<airt::Tensor<float>>& tWs,
                   airt::Executor::Bindings& bind) {
    tx = airt::Tensor<float>::random(bg.g.node(bg.x).output_shape, -0.5f, 0.5f, 1);
    bind[bg.x] = &tx;
    tWs.clear();
    tWs.reserve(bg.Ws.size());
    for (size_t i = 0; i < bg.Ws.size(); ++i) {
        tWs.push_back(airt::Tensor<float>::random(bg.g.node(bg.Ws[i]).output_shape,
                                                  -0.1f, 0.1f, 100 + i));
    }
    for (size_t i = 0; i < bg.Ws.size(); ++i) bind[bg.Ws[i]] = &tWs[i];
}

}  // namespace

// Sequential —————————————————————————————————————————————————————————————
static void bench_seq(benchmark::State& state) {
    const auto branches = static_cast<size_t>(state.range(0));
    auto bg = make_graph(branches, /*M=*/128, /*K=*/512, /*N=*/256);
    airt::Tensor<float> tx;
    std::vector<airt::Tensor<float>> tWs;
    airt::Executor::Bindings bind;
    make_bindings(bg, tx, tWs, bind);

    airt::Executor exe;
    (void)exe.run(bg.g, bg.out, bind);  // warm-up
    for (auto _ : state) {
        auto y = exe.run(bg.g, bg.out, bind);
        benchmark::DoNotOptimize(y);
    }
}
BENCHMARK(bench_seq)->Arg(1)->Arg(2)->Arg(4)->Arg(8)->UseRealTime();

// Parallel —————————————————————————————————————————————————————————————
static void bench_par(benchmark::State& state) {
    const auto branches = static_cast<size_t>(state.range(0));
    auto bg = make_graph(branches, /*M=*/128, /*K=*/512, /*N=*/256);
    airt::Tensor<float> tx;
    std::vector<airt::Tensor<float>> tWs;
    airt::Executor::Bindings bind;
    make_bindings(bg, tx, tWs, bind);

    airt::ParallelExecutor exe(/*workers=*/8);
    (void)exe.run(bg.g, bg.out, bind);  // warm-up
    for (auto _ : state) {
        auto y = exe.run(bg.g, bg.out, bind);
        benchmark::DoNotOptimize(y);
    }
}
BENCHMARK(bench_par)->Arg(1)->Arg(2)->Arg(4)->Arg(8)->UseRealTime();

BENCHMARK_MAIN();
