// airt/jit/fusion.h — pattern matcher: find fusable subgraphs in the DAG.
//
// We look for the canonical "Linear+ReLU" pattern:
//
//      x ─┐
//         ├─→ matmul ──┐
//      W ─┘            ├─→ add ───→ relu ──→ (out)
//                  b ──┘
//
// Constraints for safe fusion:
//   - matmul output must have exactly 1 consumer (the add)
//   - add output must have exactly 1 consumer (the relu)
//   - x is 2D, W is 2D, shapes compatible
//
// If matmul/add outputs are needed elsewhere, fusion would produce wrong
// results (we'd skip computing them). The use-count check guards against this.
#pragma once

#include <unordered_map>
#include <vector>

#include "airt/graph.h"

namespace airt::jit {

struct LinearReluFusion {
    TensorHandle x;
    TensorHandle W;
    TensorHandle b;
    TensorHandle matmul;    // intermediate; absorbed by fusion
    TensorHandle add;       // intermediate; absorbed by fusion
    TensorHandle relu_out;  // the "result" handle that the fusion produces
};

[[nodiscard]] inline std::unordered_map<int64_t, int> build_use_counts(const Graph& g) {
    std::unordered_map<int64_t, int> counts;
    for (const auto& n : g.nodes()) {
        for (auto in : n.inputs) ++counts[in.id];
    }
    return counts;
}

[[nodiscard]] inline std::vector<LinearReluFusion> find_linear_relu_patterns(const Graph& g) {
    std::vector<LinearReluFusion> out;
    auto uses = build_use_counts(g);

    for (const auto& relu_node : g.nodes()) {
        if (relu_node.op == nullptr || relu_node.op->name() != "relu") continue;
        if (relu_node.inputs.size() != 1) continue;

        TensorHandle add_h = relu_node.inputs[0];
        if (uses[add_h.id] != 1) continue;  // add output used elsewhere — unsafe
        const auto& add_node = g.node(add_h);
        if (add_node.op == nullptr || add_node.op->name() != "add") continue;
        if (add_node.inputs.size() != 2) continue;

        // One of the add's inputs should be a matmul output.
        for (size_t k = 0; k < 2; ++k) {
            TensorHandle matmul_h = add_node.inputs[k];
            TensorHandle bias_h   = add_node.inputs[1 - k];
            if (uses[matmul_h.id] != 1) continue;  // matmul output used elsewhere
            const auto& mm_node = g.node(matmul_h);
            if (mm_node.op == nullptr || mm_node.op->name() != "matmul") continue;
            if (mm_node.inputs.size() != 2) continue;

            out.push_back(LinearReluFusion{
                .x = mm_node.inputs[0],
                .W = mm_node.inputs[1],
                .b = bias_h,
                .matmul = matmul_h,
                .add = add_h,
                .relu_out = relu_node.id,
            });
            break;
        }
    }
    return out;
}

}  // namespace airt::jit
