# distributed-ai-runtime

> A mini distributed AI runtime in modern C++ — neural-graph execution, RPC networking, thread-pool scheduling, custom tensor serialization, mmap-backed KV store, and an LLVM-based JIT for op fusion.

## Status

🟢 **Phases 0–7 shipped.** 73 unit tests · single-process + parallel + distributed + JIT execution · LLVM 22 ORC integration.

| Phase | What it adds | State |
|---|---|---|
| 0 | CMake + Tensor + ops + tests + CI | ✅ |
| 1–2 | Op DAG + graph builder + sequential executor | ✅ |
| 3–4 | Thread pool + work-stealing + parallel scheduling | ✅ |
| 4–5 | Custom serialization + mmap-backed KV store + checkpoints | ✅ |
| 5–7 | Custom TCP RPC + multi-process distributed execution | ✅ |
| 7–10 | LLVM ORC JIT + Linear+ReLU op fusion | ✅ |
| 10–12 | Benchmark suite + plots + recorded demo | next |

## Build

```bash
cmake --preset release
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

## Run

```bash
./build/release/examples/01_mlp_forward    # 3-layer MLP forward pass
./build/release/benchmarks/bench_matmul    # matmul throughput baseline
```

## Layout

```
distributed-ai-runtime/
├── CMakeLists.txt
├── CMakePresets.json
├── include/airt/                 # public headers
│   ├── shape.h
│   ├── tensor.h
│   └── ops/                      # element-wise, matmul, activations
├── tests/                        # GoogleTest unit tests
├── examples/                     # runnable demos
├── benchmarks/                   # Google Benchmark perf tests
└── .github/workflows/ci.yml      # macOS + Linux build & test on every push
```

## Tech stack

- **Apple Clang / GCC** with C++20
- **Eigen 3.4** (header-only) for the matmul backend
- **GoogleTest** + **Google Benchmark**
- **CMake 3.25+** with **Ninja**
- (Coming weeks) **gRPC**, **LLVM ORC JIT**, **mmap KV store**

All deps fetched via CMake `FetchContent` — no global installs needed.

## Why

Real ML systems (PyTorch, TensorRT, vLLM, Apache TVM) coordinate distributed compute, schedule ops onto worker threads, serialize tensors over the wire, cache hot data, and JIT-compile fused kernels at runtime. This project reimplements those concepts from scratch in C++ to demonstrate systems-level ML infrastructure engineering.
