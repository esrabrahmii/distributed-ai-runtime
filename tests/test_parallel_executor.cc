#include <gtest/gtest.h>
#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/ops/matmul.h"
#include "airt/parallel_executor.h"

using airt::Executor;
using airt::Graph;
using airt::ParallelExecutor;
using airt::Tensor;

TEST(ParallelExecutor, MatchesSequentialOnChain) {
    Graph g;
    auto a = g.input({2, 3});
    auto b = g.input({3, 2});
    auto m = g.matmul(a, b);
    auto r = g.relu(m);

    auto ta = Tensor<float>::random({2, 3}, -1.0f, 1.0f, 1);
    auto tb = Tensor<float>::random({3, 2}, -1.0f, 1.0f, 2);

    Executor seq;
    ParallelExecutor par(4);
    auto seq_out = seq.run(g, r, {{a, &ta}, {b, &tb}});
    auto par_out = par.run(g, r, {{a, &ta}, {b, &tb}});
    EXPECT_TRUE(seq_out.equals(par_out, 1e-5f));
}

TEST(ParallelExecutor, BranchyGraphMatchesSequential) {
    // 4 parallel matmuls, summed into 1 output
    Graph g;
    auto x  = g.input({8, 16});
    auto W1 = g.input({16, 8});
    auto W2 = g.input({16, 8});
    auto W3 = g.input({16, 8});
    auto W4 = g.input({16, 8});
    auto y1 = g.matmul(x, W1);
    auto y2 = g.matmul(x, W2);
    auto y3 = g.matmul(x, W3);
    auto y4 = g.matmul(x, W4);
    auto out = g.add(g.add(y1, y2), g.add(y3, y4));

    auto tx  = Tensor<float>::random({8, 16},  -0.5f, 0.5f, 1);
    auto tW1 = Tensor<float>::random({16, 8}, -0.5f, 0.5f, 2);
    auto tW2 = Tensor<float>::random({16, 8}, -0.5f, 0.5f, 3);
    auto tW3 = Tensor<float>::random({16, 8}, -0.5f, 0.5f, 4);
    auto tW4 = Tensor<float>::random({16, 8}, -0.5f, 0.5f, 5);
    Executor::Bindings b{
        {x, &tx}, {W1, &tW1}, {W2, &tW2}, {W3, &tW3}, {W4, &tW4}};

    Executor seq;
    ParallelExecutor par(4);
    auto seq_out = seq.run(g, out, b);
    auto par_out = par.run(g, out, b);
    EXPECT_TRUE(seq_out.equals(par_out, 1e-4f));
}

TEST(ParallelExecutor, MissingBindingThrows) {
    Graph g;
    auto a = g.input({2, 2});
    auto b = g.input({2, 2});
    auto c = g.add(a, b);
    Tensor<float> ta = Tensor<float>::ones({2, 2});
    ParallelExecutor par(2);
    EXPECT_THROW({ (void)par.run(g, c, {{a, &ta}}); }, std::invalid_argument);
}
