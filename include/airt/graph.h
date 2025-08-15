// airt/graph.h — DAG of Ops.
//
// Mirrors how PyTorch's compiled graphs / TensorFlow / TVM relay all work:
// you build a DAG of nodes (each node is either an Input placeholder or an Op
// applied to other handles), then hand the DAG to an Executor.
//
// Key types:
//   TensorHandle   — strongly-typed int64 wrapper, returned by every builder
//   GraphNode      — stored in Graph; either an input or an op-node
//   Graph          — owns the nodes; provides builder methods + topo sort
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "airt/op.h"
#include "airt/shape.h"

namespace airt {

struct TensorHandle {
    int64_t id = -1;
    [[nodiscard]] bool valid() const noexcept { return id >= 0; }
    bool operator==(const TensorHandle&) const noexcept = default;
};

struct GraphNode {
    TensorHandle id;
    std::string label;                  // e.g. "input(x)" or "matmul"
    Shape output_shape;
    std::vector<TensorHandle> inputs;   // empty for Input nodes
    std::unique_ptr<Op> op;             // nullptr for Input nodes
};

class Graph {
public:
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&&) noexcept = default;
    Graph& operator=(Graph&&) noexcept = default;

    // ─── Builders ────────────────────────────────────────────────────────────
    TensorHandle input(Shape shape, std::string name = "") {
        TensorHandle h{static_cast<int64_t>(nodes_.size())};
        GraphNode node;
        node.id = h;
        node.label = "input(" + (name.empty() ? "h" + std::to_string(h.id) : name) + ")";
        node.output_shape = std::move(shape);
        node.op = nullptr;
        nodes_.push_back(std::move(node));
        return h;
    }

    TensorHandle add_op(std::unique_ptr<Op> op, std::vector<TensorHandle> inputs) {
        if (op == nullptr) throw std::invalid_argument("add_op: op is null");
        std::vector<Shape> input_shapes;
        input_shapes.reserve(inputs.size());
        for (auto h : inputs) input_shapes.push_back(get_shape_(h));
        Shape out_shape = op->infer_shape(input_shapes);

        TensorHandle h{static_cast<int64_t>(nodes_.size())};
        GraphNode node;
        node.id = h;
        node.label = op->name();
        node.output_shape = std::move(out_shape);
        node.inputs = std::move(inputs);
        node.op = std::move(op);
        nodes_.push_back(std::move(node));
        return h;
    }

    // Convenience builders — every common op gets a one-liner.
    TensorHandle matmul(TensorHandle a, TensorHandle b) {
        return add_op(std::make_unique<MatMulOp>(), {a, b});
    }
    TensorHandle add(TensorHandle a, TensorHandle b) {
        return add_op(std::make_unique<AddOp>(), {a, b});
    }
    TensorHandle multiply(TensorHandle a, TensorHandle b) {
        return add_op(std::make_unique<MultiplyOp>(), {a, b});
    }
    TensorHandle relu(TensorHandle x) { return add_op(std::make_unique<ReLUOp>(), {x}); }
    TensorHandle sigmoid(TensorHandle x) { return add_op(std::make_unique<SigmoidOp>(), {x}); }
    TensorHandle tanh_(TensorHandle x) { return add_op(std::make_unique<TanhOp>(), {x}); }

    // ─── Introspection ──────────────────────────────────────────────────────
    [[nodiscard]] size_t num_nodes() const noexcept { return nodes_.size(); }

    [[nodiscard]] const GraphNode& node(TensorHandle h) const {
        if (!h.valid() || h.id >= static_cast<int64_t>(nodes_.size())) {
            throw std::out_of_range("Graph::node: invalid handle id=" + std::to_string(h.id));
        }
        return nodes_[h.id];
    }

    [[nodiscard]] const std::vector<GraphNode>& nodes() const noexcept { return nodes_; }

    /// Topological order: output last, all dependencies before their consumer.
    [[nodiscard]] std::vector<TensorHandle> topological_order(TensorHandle output) const {
        std::vector<TensorHandle> order;
        std::unordered_set<int64_t> visited;
        std::function<void(TensorHandle)> dfs = [&](TensorHandle h) {
            if (visited.contains(h.id)) return;
            visited.insert(h.id);
            const auto& n = node(h);
            for (auto in : n.inputs) dfs(in);
            order.push_back(h);
        };
        dfs(output);
        return order;
    }

    /// Pretty-print the DAG (one line per node).
    [[nodiscard]] std::string str() const {
        std::ostringstream os;
        os << "Graph (" << nodes_.size() << " nodes):\n";
        for (const auto& n : nodes_) {
            os << "  #" << n.id.id << "  " << n.label << "  -> " << n.output_shape;
            if (!n.inputs.empty()) {
                os << "  inputs=[";
                for (size_t i = 0; i < n.inputs.size(); ++i) {
                    os << "#" << n.inputs[i].id;
                    if (i + 1 < n.inputs.size()) os << ", ";
                }
                os << "]";
            }
            os << "\n";
        }
        return os.str();
    }

private:
    std::vector<GraphNode> nodes_;

    [[nodiscard]] Shape get_shape_(TensorHandle h) const { return node(h).output_shape; }
};

}  // namespace airt

namespace std {
template <>
struct hash<airt::TensorHandle> {
    size_t operator()(const airt::TensorHandle& h) const noexcept {
        return std::hash<int64_t>{}(h.id);
    }
};
}  // namespace std
