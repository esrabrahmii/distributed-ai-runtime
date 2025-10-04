#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>
#include "airt/thread_pool.h"

using airt::ThreadPool;

TEST(ThreadPool, WorkersStartAndStop) {
    {
        ThreadPool pool(4);
        EXPECT_EQ(pool.size(), 4u);
    }
    // destructor must complete cleanly (workers joined)
    SUCCEED();
}

TEST(ThreadPool, SubmitReturnsValue) {
    ThreadPool pool(2);
    auto fut = pool.submit([] { return 42; });
    EXPECT_EQ(fut.get(), 42);
}

TEST(ThreadPool, ManyTasksAllRun) {
    ThreadPool pool(4);
    constexpr int N = 200;
    std::atomic<int> counter{0};
    std::vector<std::future<int>> futs;
    for (int i = 0; i < N; ++i) {
        futs.push_back(pool.submit([&counter, i] {
            counter.fetch_add(1, std::memory_order_relaxed);
            return i;
        }));
    }
    int sum = 0;
    for (auto& f : futs) sum += f.get();
    EXPECT_EQ(counter.load(), N);
    EXPECT_EQ(sum, N * (N - 1) / 2);
}

TEST(ThreadPool, TasksRunConcurrently) {
    // 4 sleepy tasks should finish in ~50ms, not ~200ms, when 4 workers are available.
    ThreadPool pool(4);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::future<void>> futs;
    for (int i = 0; i < 4; ++i) {
        futs.push_back(pool.submit([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }));
    }
    for (auto& f : futs) f.get();
    auto elapsed = std::chrono::steady_clock::now() - t0;
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
    // generous bound — should be ~50ms, allow up to 150ms for slow CI machines
    EXPECT_LT(ms, 150) << "expected ~50ms, got " << ms << "ms";
}

TEST(ThreadPool, ExceptionInTaskPropagatesViaFuture) {
    ThreadPool pool(2);
    auto fut = pool.submit([]() -> int { throw std::runtime_error("boom"); });
    EXPECT_THROW({ (void)fut.get(); }, std::runtime_error);
}
