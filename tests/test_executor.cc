#include <gtest/gtest.h>
#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/ops/activation.h"
#include "airt/ops/elementwise.h"
#include "airt/ops/matmul.h"

using airt::Executor;
using airt::Graph;
using airt::Shape;
using airt::Tensor;

TEST(Executor, AddTwoInputs) {
    Graph g;
    auto a = g.input({2, 2});
    auto b = g.input({2, 2});
    auto c = g.add(a, b);

    Tensor<float> ta({2, 2}, {1, 2, 3, 4});
    Tensor<float> tb({2, 2}, {10, 20, 30, 40});
    Executor exe;
    auto out = exe.run(g, c, {{a, &ta}, {b, &tb}});
    EXPECT_EQ(out.shape(), Shape({2, 2}));
    EXPECT_FLOAT_EQ(out(0, 0), 11.0f);
    EXPECT_FLOAT_EQ(out(1, 1), 44.0f);
}

TEST(Executor, ChainedOpsMatchEager) {
    Graph g;
    auto a = g.input({2, 3});
    auto b = g.input({3, 2});
    auto m = g.matmul(a, b);
    auto r = g.relu(m);

    auto ta = Tensor<float>::random({2, 3}, -1.0f, 1.0f, 1);
    auto tb = Tensor<float>::random({3, 2}, -1.0f, 1.0f, 2);
    Executor exe;
    auto graph_out = exe.run(g, r, {{a, &ta}, {b, &tb}});
    auto eager_out = airt::ops::relu(airt::ops::matmul(ta, tb));
    EXPECT_TRUE(graph_out.equals(eager_out, 1e-5f));
}

TEST(Executor, MissingBindingThrows) {
    Graph g;
    auto a = g.input({2, 2});
    auto b = g.input({2, 2});
    auto c = g.add(a, b);

    Tensor<float> ta = Tensor<float>::ones({2, 2});
    Executor exe;
    EXPECT_THROW({ (void)exe.run(g, c, {{a, &ta}}); }, std::invalid_argument);
}

TEST(Executor, BindingShapeMismatchThrows) {
    Graph g;
    auto a = g.input({2, 2});
    Tensor<float> wrong = Tensor<float>::ones({3, 3});
    Executor exe;
    EXPECT_THROW({ (void)exe.run(g, a, {{a, &wrong}}); }, std::invalid_argument);
}

TEST(Executor, MlpForwardEndToEnd) {
    // 32x10 = relu(x @ W1) @ W2 — the same shape as our example
    Graph g;
    auto x  = g.input({4, 8});
    auto W1 = g.input({8, 16});
    auto W2 = g.input({16, 3});
    auto y = g.matmul(g.relu(g.matmul(x, W1)), W2);

    auto tx  = Tensor<float>::random({4, 8},  -0.5f, 0.5f, 1);
    auto tW1 = Tensor<float>::random({8, 16}, -0.5f, 0.5f, 2);
    auto tW2 = Tensor<float>::random({16, 3}, -0.5f, 0.5f, 3);

    Executor exe;
    auto out = exe.run(g, y, {{x, &tx}, {W1, &tW1}, {W2, &tW2}});
    auto expected = airt::ops::matmul(airt::ops::relu(airt::ops::matmul(tx, tW1)), tW2);
    EXPECT_TRUE(out.equals(expected, 1e-5f));
}

TEST(Executor, SharedInputUsedMultipleTimes) {
    Graph g;
    auto x = g.input({2, 2});
    auto y = g.add(x, x);  // x + x
    Tensor<float> tx({2, 2}, {1, 2, 3, 4});
    Executor exe;
    auto out = exe.run(g, y, {{x, &tx}});
    EXPECT_FLOAT_EQ(out(0, 0), 2.0f);
    EXPECT_FLOAT_EQ(out(1, 1), 8.0f);
}
