// airt/jit_executor.h — graph executor that uses LLVM JIT'd fused kernels
// where possible, and falls back to per-op evaluation otherwise.
//
// Lifecycle:
//   1. Construct JitExecutor → sets up LLJIT, compiles linear_relu kernel.
//   2. run(g, output, bindings):
//        a. Pattern-match the graph for Linear+ReLU subgraphs.
//        b. Walk topological order; replace fused subgraphs with one JIT call.
//        c. Non-fused nodes run via the standard Op::evaluate path.
#pragma once

#if AIRT_HAVE_LLVM

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/jit/fusion.h"
#include "airt/jit/jit_engine.h"
#include "airt/jit/kernels.h"
#include "airt/tensor.h"

namespace airt {

class JitExecutor {
public:
    using Bindings = Executor::Bindings;

    JitExecutor() {
        engine_.add_ir(jit::linear_relu_ir(kKernelName));
        kernel_ = engine_.lookup<jit::LinearReluFn>(kKernelName);
    }

    [[nodiscard]] Tensor<float> run(const Graph& g, TensorHandle output,
                                    const Bindings& bindings) {
        auto fusions = jit::find_linear_relu_patterns(g);

        // Map: relu_out handle -> fusion struct (for O(1) lookup at the relu node)
        std::unordered_map<int64_t, const jit::LinearReluFusion*> by_relu;
        std::unordered_set<int64_t> consumed;
        for (const auto& f : fusions) {
            by_relu[f.relu_out.id] = &f;
            consumed.insert(f.matmul.id);
            consumed.insert(f.add.id);
        }
        last_fusion_count_ = fusions.size();

        auto order = g.topological_order(output);
        std::unordered_map<TensorHandle, Tensor<float>> tensors;
        tensors.reserve(order.size());

        auto bind_or_compute = [&](TensorHandle h) -> Tensor<float>& {
            auto it = tensors.find(h);
            if (it != tensors.end()) return it->second;
            // not computed and not bound — populated lazily below
            throw std::logic_error("JitExecutor: tensor missing for handle " +
                                   std::to_string(h.id));
        };

        for (auto h : order) {
            if (consumed.contains(h.id)) continue;  // skip nodes folded into a fusion

            // Fusion site: this is the fusion's relu_out
            if (auto fit = by_relu.find(h.id); fit != by_relu.end()) {
                const auto& f = *fit->second;
                // Make sure inputs to the fusion exist
                materialize_input_(g, f.x, bindings, tensors);
                materialize_input_(g, f.W, bindings, tensors);
                materialize_input_(g, f.b, bindings, tensors);

                const Tensor<float>& X = bind_or_compute(f.x);
                const Tensor<float>& W = bind_or_compute(f.W);
                const Tensor<float>& B = bind_or_compute(f.b);

                const auto Mn = static_cast<int64_t>(X.shape()[0]);
                const auto Kn = static_cast<int64_t>(X.shape()[1]);
                const auto Nn = static_cast<int64_t>(W.shape()[1]);
                Tensor<float> out(Shape{static_cast<size_t>(Mn), static_cast<size_t>(Nn)});
                kernel_(X.data(), W.data(), B.data(), out.data(), Mn, Kn, Nn);
                tensors.emplace(h, std::move(out));
                continue;
            }

            // Standard execution
            const auto& n = g.node(h);
            if (n.op == nullptr) {
                materialize_input_(g, h, bindings, tensors);
            } else {
                std::vector<const Tensor<float>*> ptrs;
                ptrs.reserve(n.inputs.size());
                for (auto in : n.inputs) ptrs.push_back(&tensors.at(in));
                tensors.emplace(h, n.op->evaluate(ptrs));
            }
        }

        return std::move(tensors.at(output));
    }

    /// How many fusions fired on the most recent run (handy for the demo).
    [[nodiscard]] size_t last_fusion_count() const noexcept { return last_fusion_count_; }

private:
    static constexpr const char* kKernelName = "airt_linear_relu_v1";

    jit::JitEngine engine_;
    jit::LinearReluFn kernel_ = nullptr;
    size_t last_fusion_count_ = 0;

    static void materialize_input_(const Graph& g, TensorHandle h, const Bindings& bindings,
                                   std::unordered_map<TensorHandle, Tensor<float>>& tensors) {
        if (tensors.contains(h)) return;
        const auto& n = g.node(h);
        if (n.op != nullptr) return;  // non-input — will be computed in topo walk
        auto it = bindings.find(h);
        if (it == bindings.end()) {
            throw std::invalid_argument("JitExecutor: input " + n.label +
                                        " (#" + std::to_string(h.id) + ") not bound");
        }
        if (it->second->shape() != n.output_shape) {
            throw std::invalid_argument("JitExecutor: bound shape " +
                                        it->second->shape().str() + " != declared " +
                                        n.output_shape.str());
        }
        tensors.emplace(h, *it->second);
    }
};

}  // namespace airt

#endif  // AIRT_HAVE_LLVM
