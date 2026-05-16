# distributed-ai-runtime

> A mini distributed AI runtime in modern C++ — neural-graph execution, RPC networking, thread-pool scheduling, custom tensor serialization, mmap-backed KV store, and an LLVM-based JIT for op fusion.

A from-scratch C++ reimplementation of the building blocks behind real ML systems (PyTorch, TensorRT, vLLM, Apache TVM) — built to demonstrate systems-level ML infrastructure engineering end-to-end.

## Demo

<p align="center">
  <img src="demo-images/image.png" width="700" alt="Runtime overview" /><br/>
  <img src="demo-images/image%20copy.png" width="700" alt="Parallel execution" /><br/>
  <img src="demo-images/image%20copy%202.png" width="700" alt="Distributed RPC" /><br/>
  <img src="demo-images/image%20copy%203.png" width="700" alt="JIT op fusion" /><br/>
  <img src="demo-images/image%20copy%204.png" width="700" alt="Benchmark output" />
</p>

<img width="813" height="648" alt="image" src="https://github.com/user-attachments/assets/74436ef8-3031-4d4c-8ae1-c618e9b5dda3" />


## How it works

- **Op DAG + graph builder** — neural networks expressed as a directed acyclic graph of typed ops (matmul, elementwise, activations). A topological-order scheduler runs the graph sequentially or in parallel.
- **Work-stealing thread pool** — per-worker deques with lock-free push/pop on the owner side; idle workers steal from the back of others' deques to keep cores hot.
- **Custom binary tensor serialization** — fixed header (magic + shape + dtype) followed by raw bytes; zero-copy load via `mmap` into the KV store for fast checkpoint resume.
- **TCP RPC layer** — hand-written length-prefixed framing over plain sockets; workers register, the coordinator dispatches subgraphs, results stream back.
- **LLVM 22 ORC JIT** — at runtime, fused patterns like `Linear → ReLU` are lowered to a single LLVM IR module, compiled, and swapped into the graph in place of the two ops.
- 73 GoogleTest unit tests across all subsystems; CI runs the full suite on macOS + Linux on every push.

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
