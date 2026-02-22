// airt/distributed_executor.h — runs a graph by shipping each op to a remote
// worker over TCP RPC. Round-robins ops across workers.
//
// Design (v1, simple):
//   - Coordinator holds all intermediate tensors locally.
//   - For each op (in topological order), pick the next worker, send inputs,
//     receive output, store locally.
//   - Inputs come from the user-provided bindings or from previous outputs.
//
// This is INTENTIONALLY simple — every input tensor is shipped over the wire
// each time. A real production runtime caches hot tensors on workers (we
// already have the KvStore for that — week 8 polish item).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/rpc/client.h"
#include "airt/tensor.h"
#include "airt/thread_pool.h"

namespace airt {

struct WorkerEndpoint {
    std::string host;
    uint16_t port;
};

/// One TCP connection + a mutex so we don't interleave frames on it.
struct WorkerHandle {
    std::unique_ptr<rpc::Client> client;
    std::mutex mtx;
};

class DistributedExecutor {
public:
    using Bindings = Executor::Bindings;

    explicit DistributedExecutor(std::vector<WorkerEndpoint> workers,
                                 size_t client_pool_threads = 0,
                                 std::chrono::milliseconds connect_timeout =
                                     std::chrono::milliseconds(2000)) {
        if (workers.empty()) throw std::invalid_argument("DistributedExecutor: no workers");
        workers_.reserve(workers.size());
        for (auto& w : workers) {
            auto wh = std::make_unique<WorkerHandle>();
            wh->client = connect_with_retry_(w.host, w.port, connect_timeout);
            (void)wh->client->ping();
            workers_.push_back(std::move(wh));
        }
        if (client_pool_threads == 0) client_pool_threads = workers_.size();
        pool_ = std::make_unique<ThreadPool>(client_pool_threads);
    }

private:
    static std::unique_ptr<rpc::Client> connect_with_retry_(
        const std::string& host, uint16_t port, std::chrono::milliseconds timeout) {
        auto deadline = std::chrono::steady_clock::now() + timeout;
        std::string last_err;
        while (std::chrono::steady_clock::now() < deadline) {
            try {
                return std::make_unique<rpc::Client>(host, port);
            } catch (const std::exception& e) {
                last_err = e.what();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        throw std::runtime_error("DistributedExecutor: failed to connect to " + host +
                                 ":" + std::to_string(port) + " — " + last_err);
    }

public:

    [[nodiscard]] size_t num_workers() const noexcept { return workers_.size(); }

    [[nodiscard]] Tensor<float> run(const Graph& g, TensorHandle output,
                                    const Bindings& bindings) {
        auto order = g.topological_order(output);
        std::unordered_map<TensorHandle, std::shared_future<Tensor<float>>> futs;
        futs.reserve(order.size());

        std::atomic<size_t> next_worker{0};

        for (auto h : order) {
            const auto& n = g.node(h);
            if (n.op == nullptr) {
                auto it = bindings.find(h);
                if (it == bindings.end())
                    throw std::invalid_argument("DistributedExecutor: input " + n.label +
                                                " (#" + std::to_string(h.id) + ") not bound");
                std::promise<Tensor<float>> p;
                p.set_value(*it->second);
                futs[h] = p.get_future().share();
            } else {
                std::vector<std::shared_future<Tensor<float>>> in_futs;
                in_futs.reserve(n.inputs.size());
                for (auto in : n.inputs) in_futs.push_back(futs.at(in));
                std::string op_name = n.op->name();
                WorkerHandle* worker =
                    workers_[next_worker.fetch_add(1) % workers_.size()].get();

                auto task = [worker, op_name = std::move(op_name),
                             ifs = std::move(in_futs)]() mutable -> Tensor<float> {
                    std::vector<Tensor<float>> tensors;
                    tensors.reserve(ifs.size());
                    for (auto& f : ifs) tensors.push_back(f.get());
                    std::vector<const Tensor<float>*> ptrs;
                    ptrs.reserve(tensors.size());
                    for (auto& t : tensors) ptrs.push_back(&t);
                    std::lock_guard lk(worker->mtx);
                    return worker->client->execute(op_name, ptrs);
                };
                futs[h] = pool_->submit(std::move(task)).share();
            }
        }

        return futs.at(output).get();
    }

private:
    std::vector<std::unique_ptr<WorkerHandle>> workers_;
    std::unique_ptr<ThreadPool> pool_;
};

}  // namespace airt
