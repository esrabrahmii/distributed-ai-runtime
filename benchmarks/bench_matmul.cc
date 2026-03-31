// benchmarks/bench_matmul.cc — baseline matmul throughput.
// Records the day-1 number; week 3+ thread-pool work and week 7+ JIT work
// will be benchmarked against this.
#include <benchmark/benchmark.h>
#include "airt/ops/matmul.h"
#include "airt/tensor.h"

static void bench_matmul_f32(benchmark::State& state) {
    const auto N = static_cast<size_t>(state.range(0));
    const auto a = airt::Tensor<float>::random({N, N}, -1.0f, 1.0f, 1);
    const auto b = airt::Tensor<float>::random({N, N}, -1.0f, 1.0f, 2);
    for (auto _ : state) {
        auto c = airt::ops::matmul(a, b);
        benchmark::DoNotOptimize(c);
    }
    // 2*N^3 FLOPs per matmul
    state.counters["GFLOPS"] = benchmark::Counter(
        static_cast<double>(2) * N * N * N * state.iterations(),
        benchmark::Counter::kIsRate, benchmark::Counter::kIs1000);
}
BENCHMARK(bench_matmul_f32)->Arg(64)->Arg(256)->Arg(512)->Arg(1024);

BENCHMARK_MAIN();
