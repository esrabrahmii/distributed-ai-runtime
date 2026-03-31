// examples/05_distributed.cc — multi-process distributed execution.
//
// What it does:
//   1. Forks 3 `airt_worker` subprocesses (each on its own TCP port).
//   2. Coordinator builds a multi-branch graph.
//   3. Connects to all 3 workers, pings them.
//   4. Runs the graph distributed (round-robin op→worker assignment).
//   5. Cross-checks: result must match the single-process Executor exactly.
//   6. Cleanly SIGTERMs the workers on exit.
//
// On screen during the demo: the coordinator's log + the 3 workers' logs
// interleave — perfect screenshot of "real distributed execution."
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "airt/distributed_executor.h"
#include "airt/executor.h"
#include "airt/graph.h"
#include "airt/tensor.h"

namespace {

struct WorkerProc {
    pid_t pid;
    uint16_t port;
};

WorkerProc spawn_worker(const std::filesystem::path& bin, uint16_t port) {
    pid_t pid = ::fork();
    if (pid == 0) {
        // child: become the worker
        std::string port_str = std::to_string(port);
        ::execl(bin.c_str(), "airt_worker", port_str.c_str(), nullptr);
        std::cerr << "execl failed\n";
        _exit(1);
    }
    if (pid < 0) throw std::runtime_error("fork failed");
    return {pid, port};
}

void stop_workers(std::vector<WorkerProc>& procs) {
    for (auto& w : procs) ::kill(w.pid, SIGTERM);
    // Give them a moment to clean up, then SIGKILL stragglers.
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    for (auto& w : procs) {
        while (std::chrono::steady_clock::now() < deadline) {
            int status = 0;
            pid_t r = ::waitpid(w.pid, &status, WNOHANG);
            if (r == w.pid) goto next;
            if (r == -1) goto next;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        ::kill(w.pid, SIGKILL);
        ::waitpid(w.pid, nullptr, 0);
    next:;
    }
}

template <typename Fn>
double timed_us(Fn&& fn) {
    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now();
    fn();
    return std::chrono::duration<double, std::micro>(clk::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    using namespace airt;

    std::filesystem::path worker_bin = "build/release/apps/worker/airt_worker";
    if (argc > 1) worker_bin = argv[1];
    if (!std::filesystem::exists(worker_bin)) {
        std::cerr << "Cannot find " << worker_bin
                  << " — pass its path as arg 1.\n";
        return 1;
    }

    std::cout << "── Spawning 3 worker processes ───────────────\n";
    std::vector<WorkerProc> procs;
    procs.reserve(3);
    for (uint16_t port : {50061, 50062, 50063}) {
        procs.push_back(spawn_worker(worker_bin, port));
        std::cout << "  worker pid=" << procs.back().pid
                  << " port=" << port << "\n";
    }

    // Wait briefly for workers to listen()
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    try {
        std::vector<WorkerEndpoint> endpoints{
            {"127.0.0.1", 50061}, {"127.0.0.1", 50062}, {"127.0.0.1", 50063}};
        DistributedExecutor dexe(endpoints);

        std::cout << "\n── Pinging workers ───────────────────────────\n";
        for (auto& ep : endpoints) {
            rpc::Client probe(ep.host, ep.port);
            std::cout << "  " << ep.host << ":" << ep.port << "  →  "
                      << probe.ping() << "\n";
        }

        // ─── Build a 4-branch graph ──────────────────────────────────────
        Graph g;
        constexpr size_t M = 64, K = 256, N = 128;
        auto x  = g.input({M, K}, "x");
        auto W1 = g.input({K, N}, "W1");
        auto W2 = g.input({K, N}, "W2");
        auto W3 = g.input({K, N}, "W3");
        auto W4 = g.input({K, N}, "W4");
        auto out = g.add(g.add(g.matmul(x, W1), g.matmul(x, W2)),
                         g.add(g.matmul(x, W3), g.matmul(x, W4)));

        std::cout << "\n── Graph (will be distributed across 3 workers) ──\n";
        std::cout << g.str();

        auto tx  = Tensor<float>::random({M, K}, -0.5f, 0.5f, 1);
        auto tW1 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 11);
        auto tW2 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 13);
        auto tW3 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 17);
        auto tW4 = Tensor<float>::random({K, N}, -0.1f, 0.1f, 19);
        Executor::Bindings binds{
            {x, &tx}, {W1, &tW1}, {W2, &tW2}, {W3, &tW3}, {W4, &tW4}};

        std::cout << "\n── Running on " << dexe.num_workers() << " workers ─────\n";
        Tensor<float> dist_out;
        double dist_us = timed_us([&] { dist_out = dexe.run(g, out, binds); });

        Executor seq;
        Tensor<float> seq_out;
        double seq_us = timed_us([&] { seq_out = seq.run(g, out, binds); });

        bool match = dist_out.equals(seq_out, 1e-5f);
        std::cout << std::fixed << std::setprecision(1);
        std::cout << "  Distributed time   : " << dist_us << " µs\n";
        std::cout << "  Sequential (local) : " << seq_us  << " µs\n";
        std::cout << "  Output matches?    : " << (match ? "✓ YES" : "✗ NO") << "\n";
        std::cout << "  Output preview     : " << dist_out << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[coordinator] ERROR: " << e.what() << "\n";
        stop_workers(procs);
        return 2;
    }

    std::cout << "\n── Shutting down workers ─────────────────────\n";
    stop_workers(procs);
    std::cout << "  done.\n";
    return 0;
}
