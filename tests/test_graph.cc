#include <gtest/gtest.h>
#include "airt/graph.h"

using airt::Graph;
using airt::Shape;

TEST(Graph, EmptyGraph) {
    Graph g;
    EXPECT_EQ(g.num_nodes(), 0u);
}

TEST(Graph, InputNodeShape) {
    Graph g;
    auto x = g.input({4, 8}, "x");
    EXPECT_TRUE(x.valid());
    EXPECT_EQ(g.num_nodes(), 1u);
    EXPECT_EQ(g.node(x).output_shape, Shape({4, 8}));
    EXPECT_TRUE(g.node(x).op == nullptr);
}

TEST(Graph, MatmulInfersOutputShape) {
    Graph g;
    auto a = g.input({2, 3}, "a");
    auto b = g.input({3, 5}, "b");
    auto c = g.matmul(a, b);
    EXPECT_EQ(g.node(c).output_shape, Shape({2, 5}));
    EXPECT_EQ(g.node(c).label, "matmul");
    EXPECT_EQ(g.node(c).inputs.size(), 2u);
}

TEST(Graph, MatmulMismatchThrows) {
    Graph g;
    auto a = g.input({2, 3});
    auto b = g.input({4, 5});  // 3 != 4
    EXPECT_THROW(g.matmul(a, b), std::invalid_argument);
}

TEST(Graph, ChainedMlpShape) {
    Graph g;
    auto x = g.input({32, 784}, "x");
    auto W1 = g.input({784, 256}, "W1");
    auto h  = g.relu(g.matmul(x, W1));
    auto W2 = g.input({256, 10}, "W2");
    auto y = g.matmul(h, W2);
    EXPECT_EQ(g.node(y).output_shape, Shape({32, 10}));
    // 6 nodes: x, W1, matmul, relu, W2, matmul
    EXPECT_EQ(g.num_nodes(), 6u);
}

TEST(Graph, TopologicalOrderIsConsistent) {
    Graph g;
    auto a = g.input({2, 2});
    auto b = g.input({2, 2});
    auto c = g.add(a, b);    // depends on a, b
    auto d = g.relu(c);      // depends on c
    auto order = g.topological_order(d);
    ASSERT_EQ(order.size(), 4u);
    // a and b come before c, c comes before d
    auto pos = [&](airt::TensorHandle h) {
        return std::find_if(order.begin(), order.end(),
                            [&](auto x) { return x == h; }) - order.begin();
    };
    EXPECT_LT(pos(a), pos(c));
    EXPECT_LT(pos(b), pos(c));
    EXPECT_LT(pos(c), pos(d));
    EXPECT_EQ(order.back(), d);
}

TEST(Graph, TopologicalOrderDedupesSharedInputs) {
    Graph g;
    auto x = g.input({2, 2});
    auto y = g.add(x, x);  // x is its own input twice
    auto order = g.topological_order(y);
    EXPECT_EQ(order.size(), 2u);  // x once, y once
}

TEST(Graph, StrIncludesLabelsAndShapes) {
    Graph g;
    auto x = g.input({3, 4}, "x");
    g.relu(x);
    auto s = g.str();
    EXPECT_NE(s.find("input(x)"), std::string::npos);
    EXPECT_NE(s.find("relu"), std::string::npos);
    EXPECT_NE(s.find("(3,4)"), std::string::npos);
}
