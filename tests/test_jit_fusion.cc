#if AIRT_HAVE_LLVM

#include <gtest/gtest.h>
#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/jit/fusion.h"
#include "airt/jit_executor.h"
#include "airt/tensor.h"

using airt::Executor;
using airt::Graph;
using airt::JitExecutor;
using airt::Tensor;

// ─── Pattern matcher tests ───────────────────────────────────────────────────

TEST(Fusion, FindsLinearReluPattern) {
    Graph g;
    auto x  = g.input({4, 8});
    auto W  = g.input({8, 4});
    auto b  = g.input({4, 4});
    auto y  = g.relu(g.add(g.matmul(x, W), b));
    auto fs = airt::jit::find_linear_relu_patterns(g);
    ASSERT_EQ(fs.size(), 1u);
    EXPECT_EQ(fs[0].x, x);
    EXPECT_EQ(fs[0].W, W);
    EXPECT_EQ(fs[0].b, b);
    EXPECT_EQ(fs[0].relu_out, y);
}

TEST(Fusion, FindsTwoLinearReluPatternsInMlp) {
    // 3-layer MLP with 2 hidden layers
    Graph g;
    auto x   = g.input({4, 8});
    auto W1  = g.input({8, 16});
    auto b1  = g.input({4, 16});
    auto h1  = g.relu(g.add(g.matmul(x, W1), b1));
    auto W2  = g.input({16, 8});
    auto b2  = g.input({4, 8});
    auto h2  = g.relu(g.add(g.matmul(h1, W2), b2));
    auto W3  = g.input({8, 3});
    auto y   = g.matmul(h2, W3);
    (void)y;
    auto fs = airt::jit::find_linear_relu_patterns(g);
    EXPECT_EQ(fs.size(), 2u);
}

TEST(Fusion, RejectsWhenMatmulOutputIsShared) {
    // matmul output is consumed by both add (for fusion) AND relu (separately).
    // Fusing would skip computing the matmul, breaking the second consumer.
    Graph g;
    auto x  = g.input({2, 2});
    auto W  = g.input({2, 2});
    auto b  = g.input({2, 2});
    auto m  = g.matmul(x, W);
    auto a  = g.add(m, b);
    auto r1 = g.relu(a);
    auto r2 = g.relu(m);  // second consumer of matmul
    (void)r1;
    (void)r2;
    auto fs = airt::jit::find_linear_relu_patterns(g);
    EXPECT_EQ(fs.size(), 0u);
}

TEST(Fusion, RejectsBareReluWithoutAdd) {
    Graph g;
    auto x = g.input({2, 2});
    g.relu(x);
    auto fs = airt::jit::find_linear_relu_patterns(g);
    EXPECT_EQ(fs.size(), 0u);
}

// ─── End-to-end JitExecutor tests ────────────────────────────────────────────

TEST(JitExecutor, MatchesEagerOnSingleLayer) {
    Graph g;
    auto x = g.input({4, 8});
    auto W = g.input({8, 4});
    auto b = g.input({4, 4});
    auto y = g.relu(g.add(g.matmul(x, W), b));

    auto tx = Tensor<float>::random({4, 8}, -1.0f, 1.0f, 1);
    auto tW = Tensor<float>::random({8, 4}, -0.5f, 0.5f, 2);
    auto tb = Tensor<float>::random({4, 4}, -0.1f, 0.1f, 3);

    Executor seq;
    JitExecutor jit;
    auto eager = seq.run(g, y, {{x, &tx}, {W, &tW}, {b, &tb}});
    auto jited = jit.run(g, y, {{x, &tx}, {W, &tW}, {b, &tb}});

    EXPECT_EQ(jit.last_fusion_count(), 1u);
    EXPECT_TRUE(eager.equals(jited, 1e-4f));
}

TEST(JitExecutor, MatchesEagerOn2LayerMlp) {
    Graph g;
    auto x  = g.input({2, 4});
    auto W1 = g.input({4, 6});
    auto b1 = g.input({2, 6});
    auto h  = g.relu(g.add(g.matmul(x, W1), b1));
    auto W2 = g.input({6, 3});
    auto b2 = g.input({2, 3});
    auto y  = g.relu(g.add(g.matmul(h, W2), b2));

    auto tx  = Tensor<float>::random({2, 4}, -0.5f, 0.5f, 1);
    auto tW1 = Tensor<float>::random({4, 6}, -0.2f, 0.2f, 2);
    auto tb1 = Tensor<float>::random({2, 6}, -0.1f, 0.1f, 3);
    auto tW2 = Tensor<float>::random({6, 3}, -0.2f, 0.2f, 4);
    auto tb2 = Tensor<float>::random({2, 3}, -0.1f, 0.1f, 5);

    Executor seq;
    JitExecutor jit;
    Executor::Bindings binds{
        {x, &tx}, {W1, &tW1}, {b1, &tb1}, {W2, &tW2}, {b2, &tb2}};
    auto eager = seq.run(g, y, binds);
    auto jited = jit.run(g, y, binds);
    EXPECT_EQ(jit.last_fusion_count(), 2u);
    EXPECT_TRUE(eager.equals(jited, 1e-4f));
}

TEST(JitExecutor, FallsBackOnNonFusableGraph) {
    Graph g;
    auto a = g.input({2, 2});
    auto b = g.input({2, 2});
    auto out = g.add(a, b);  // no relu, nothing to fuse
    auto ta = Tensor<float>::random({2, 2}, -1.0f, 1.0f, 1);
    auto tb = Tensor<float>::random({2, 2}, -1.0f, 1.0f, 2);

    Executor seq;
    JitExecutor jit;
    auto eager = seq.run(g, out, {{a, &ta}, {b, &tb}});
    auto jited = jit.run(g, out, {{a, &ta}, {b, &tb}});
    EXPECT_EQ(jit.last_fusion_count(), 0u);
    EXPECT_TRUE(eager.equals(jited, 1e-6f));
}

#else  // !AIRT_HAVE_LLVM

#include <gtest/gtest.h>
TEST(Fusion, BuildWithoutLLVM) { GTEST_SKIP() << "LLVM not enabled"; }

#endif
