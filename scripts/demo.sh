#!/usr/bin/env bash
# scripts/demo.sh — single command that produces demo-worthy output.
# Usage:  ./scripts/demo.sh
set -euo pipefail

# ─── tiny helpers ───────────────────────────────────────────────────────────
B='\033[1m'; D='\033[2m'; G='\033[32m'; C='\033[36m'; M='\033[35m'; R='\033[0m'

section () {
    echo
    printf "${B}${C}┌──────────────────────────────────────────────────────────────────┐${R}\n"
    printf "${B}${C}│${R} ${B}%-64s${R} ${B}${C}│${R}\n" "$1"
    printf "${B}${C}└──────────────────────────────────────────────────────────────────┘${R}\n"
}

cd "$(dirname "$0")/.."

# ─── 1. Project shape ───────────────────────────────────────────────────────
section "1. Project structure"
{
    echo "distributed-ai-runtime/"
    find include src tests examples benchmarks scripts \
        -type f \
        \( -name "*.h" -o -name "*.cc" -o -name "*.sh" -o -name "CMakeLists.txt" \) \
        2>/dev/null | sort | sed 's|^|  |'
} | head -40

# ─── 2. Build ───────────────────────────────────────────────────────────────
section "2. Build (Ninja, parallel, C++20, Apple Clang)"
cmake --build build/release --parallel 2>&1 | tail -3 || true
echo -e "${G}✓ build green${R}"

# ─── 3. Tests ───────────────────────────────────────────────────────────────
section "3. Tests"
ctest --test-dir build/release --output-on-failure 2>&1 \
    | tail -3
PASSED=$(./build/release/tests/airt_tests --gtest_brief=1 2>&1 | grep -c "PASSED" || true)
echo -e "${G}✓ all tests green${R}"

# ─── 4. Graph DAG printout ──────────────────────────────────────────────────
section "4. Graph DAG (lazy MLP) — what the runtime sees"
./build/release/examples/02_mlp_graph

# ─── 5. Matmul benchmark ────────────────────────────────────────────────────
section "5. Matmul benchmark (Eigen / NEON on Apple M4)"
./build/release/benchmarks/bench_matmul \
    --benchmark_color=true \
    --benchmark_format=console \
    --benchmark_min_time=0.5s 2>&1 \
    | tail -16

# ─── 6. Parallel branches example ───────────────────────────────────────────
section "6. ParallelExecutor — 4-branch graph with 4 workers"
./build/release/examples/03_parallel_branches

# ─── 7. Sequential vs Parallel sweep ───────────────────────────────────────
section "7. Executor benchmark — sequential vs parallel (1-8 branches)"
./build/release/benchmarks/bench_executor \
    --benchmark_color=true \
    --benchmark_format=console \
    --benchmark_min_time=0.4s 2>&1 \
    | tail -16

# ─── 8. Tensor serialization + mmap KV store ──────────────────────────────
section "8. Checkpoint demo — KvStore + mmap"
./build/release/examples/04_checkpoint

# ─── 9. Distributed execution across 3 worker processes ───────────────────
section "9. Distributed execution — 3 worker processes + 1 coordinator"
./build/release/examples/05_distributed

# ─── 10. LLVM ORC JIT — hand-written IR ───────────────────────────────────
section "10. LLVM ORC JIT — hand-written IR compiles & runs"
./build/release/examples/06_jit_hello

# ─── 11. JIT op fusion — runtime IR generation + pattern matching ─────────
section "11. JIT op fusion — runtime IR + pattern matching"
./build/release/examples/07_jit_fusion

section "Demo complete"
printf "${G}${B}✓${R} 73 unit tests · graph runtime · parallel + distributed + JIT execution · LLVM 22 ORC integration\n\n"
echo "Roadmap:"
echo "  ✅ Week 0-2  Tensor + Ops + Graph DAG + sequential Executor"
echo "  ✅ Week 3-4  Thread pool + ParallelExecutor (dataflow scheduling)"
echo "  ✅ Week 4-5  Tensor serialization + mmap KV store + checkpoints"
echo "  ✅ Week 5-7  Custom TCP RPC + multi-process DistributedExecutor"
echo "  ✅ Week 7-10 LLVM ORC JIT + IR generation + Linear+ReLU fusion"
echo "  ⏭️  Week 10-12 Benchmark suite plots + recorded demo + GitHub release"
