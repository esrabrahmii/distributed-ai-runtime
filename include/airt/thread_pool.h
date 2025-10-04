// airt/thread_pool.h — fixed-size thread pool with std::jthread + std::future.
//
// Day-1 design: single mutex-protected task queue. This is the simplest
// correct design and is plenty fast when ops are heavy (matmul = ms),
// because mutex contention is dwarfed by compute. We can swap to per-worker
// work-stealing deques later if profiling shows queue contention.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace airt {

class ThreadPool {
public:
    explicit ThreadPool(size_t num_workers = std::thread::hardware_concurrency()) {
        if (num_workers == 0) num_workers = 1;
        workers_.reserve(num_workers);
        for (size_t i = 0; i < num_workers; ++i) {
            workers_.emplace_back([this](std::stop_token st) { worker_loop_(st); });
        }
    }

    // Non-copyable, non-movable (workers hold pointers to *this).
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    ~ThreadPool() {
        for (auto& w : workers_) w.request_stop();
        cv_.notify_all();
        // std::jthread joins automatically in its destructor
    }

    [[nodiscard]] size_t size() const noexcept { return workers_.size(); }

    [[nodiscard]] size_t in_flight() const noexcept { return in_flight_.load(); }

    /// Submit a callable returning R; get a future<R>. The pool owns the task.
    template <typename F>
    [[nodiscard]] auto submit(F&& f) -> std::future<std::invoke_result_t<std::decay_t<F>>> {
        using R = std::invoke_result_t<std::decay_t<F>>;
        auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
        auto fut = task->get_future();
        {
            std::lock_guard lk(mtx_);
            tasks_.emplace([task]() mutable { (*task)(); });
        }
        cv_.notify_one();
        return fut;
    }

private:
    void worker_loop_(std::stop_token st) {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock lk(mtx_);
                cv_.wait(lk, [&] { return st.stop_requested() || !tasks_.empty(); });
                if (st.stop_requested() && tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            ++in_flight_;
            task();
            --in_flight_;
        }
    }

    std::vector<std::jthread> workers_;
    std::queue<std::function<void()>> tasks_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<size_t> in_flight_{0};
};

}  // namespace airt
