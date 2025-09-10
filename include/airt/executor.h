// airt/executor.h — sequential graph executor.
//
// Walks the graph in topological order; for each node, gathers input tensors
// and either fetches the binding (Input nodes) or calls op->evaluate (Op
// nodes). Stores intermediate tensors in a hash map keyed by TensorHandle.
//
// In week 3 we add a thread-pool executor that runs independent ops in
// parallel; in week 7 we add a JIT executor that compiles fused kernels.
// They'll all implement the same `run(...)` interface.
#pragma once

#include <stdexcept>
#include <string>
#include <unordered_map>

#include "airt/graph.h"
#include "airt/tensor.h"

namespace airt {

class Executor {
public:
    using Bindings = std::unordered_map<TensorHandle, const Tensor<float>*>;

    /// Runs the graph and returns the materialized output tensor (by value).
    [[nodiscard]] Tensor<float> run(const Graph& g, TensorHandle output,
                                    const Bindings& bindings) const {
        auto order = g.topological_order(output);
        std::unordered_map<TensorHandle, Tensor<float>> tensors;
        tensors.reserve(order.size());

        for (auto h : order) {
            const auto& n = g.node(h);
            if (n.op == nullptr) {
                // Input — must be bound.
                auto it = bindings.find(h);
                if (it == bindings.end()) {
                    throw std::invalid_argument("Executor: input " + n.label +
                                                " (#" + std::to_string(h.id) +
                                                ") is not bound");
                }
                if (it->second->shape() != n.output_shape) {
                    throw std::invalid_argument("Executor: bound shape " +
                                                it->second->shape().str() +
                                                " != declared " +
                                                n.output_shape.str() +
                                                " for input #" +
                                                std::to_string(h.id));
                }
                tensors[h] = *it->second;  // copy in
            } else {
                std::vector<const Tensor<float>*> input_ptrs;
                input_ptrs.reserve(n.inputs.size());
                for (auto in_h : n.inputs) {
                    input_ptrs.push_back(&tensors.at(in_h));
                }
                tensors[h] = n.op->evaluate(input_ptrs);
            }
        }

        return std::move(tensors.at(output));
    }
};

}  // namespace airt
