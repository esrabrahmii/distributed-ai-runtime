// airt/parallel_executor.h — dataflow executor that runs independent ops
// on different threads via the ThreadPool.
//
// Strategy: every node's output is a std::shared_future<Tensor<float>>. An op
// task waits on its inputs' futures, runs the op, and resolves its own future.
// Inputs feed in as already-resolved futures. The pool drains the work as
// dependencies clear; sibling subtrees execute concurrently on different
// cores.
//
// Same `run(...)` signature as the sequential Executor — drop-in replaceable.
#pragma once

#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "airt/executor.h"  // Bindings alias
#include "airt/graph.h"
#include "airt/tensor.h"
#include "airt/thread_pool.h"

namespace airt {

class ParallelExecutor {
public:
    using Bindings = Executor::Bindings;

    explicit ParallelExecutor(size_t num_workers = std::thread::hardware_concurrency())
        : pool_(std::make_unique<ThreadPool>(num_workers)) {}

    [[nodiscard]] size_t num_threads() const noexcept { return pool_->size(); }

    [[nodiscard]] Tensor<float> run(const Graph& g, TensorHandle output,
                                    const Bindings& bindings) {
        auto order = g.topological_order(output);
        std::unordered_map<TensorHandle, std::shared_future<Tensor<float>>> futures;
        futures.reserve(order.size());

        for (auto h : order) {
            const auto& n = g.node(h);

            if (n.op == nullptr) {
                // Input — already-resolved future
                auto it = bindings.find(h);
                if (it == bindings.end()) {
                    throw std::invalid_argument("ParallelExecutor: input " + n.label +
                                                " (#" + std::to_string(h.id) + ") not bound");
                }
                if (it->second->shape() != n.output_shape) {
                    throw std::invalid_argument("ParallelExecutor: bound shape " +
                                                it->second->shape().str() + " != declared " +
                                                n.output_shape.str());
                }
                std::promise<Tensor<float>> p;
                p.set_value(*it->second);
                futures[h] = p.get_future().share();
            } else {
                // Op — submit a task that waits for its inputs
                std::vector<std::shared_future<Tensor<float>>> in_futs;
                in_futs.reserve(n.inputs.size());
                for (auto in_h : n.inputs) {
                    in_futs.push_back(futures.at(in_h));
                }
                const Op* op_ptr = n.op.get();

                auto task = [op_ptr, ifs = std::move(in_futs)]() mutable -> Tensor<float> {
                    std::vector<Tensor<float>> tensors;
                    tensors.reserve(ifs.size());
                    for (auto& f : ifs) {
                        tensors.push_back(f.get());  // blocks until input ready
                    }
                    std::vector<const Tensor<float>*> ptrs;
                    ptrs.reserve(tensors.size());
                    for (auto& t : tensors) ptrs.push_back(&t);
                    return op_ptr->evaluate(ptrs);
                };

                futures[h] = pool_->submit(std::move(task)).share();
            }
        }

        return futures.at(output).get();
    }

private:
    // unique_ptr so ParallelExecutor itself stays movable;
    // ThreadPool members are non-movable (workers hold pointers).
    std::unique_ptr<ThreadPool> pool_;
};

}  // namespace airt
