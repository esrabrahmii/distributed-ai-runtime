// examples/01_mlp_forward.cc — runnable demo of a 3-layer MLP forward pass
// using only the airt primitives. Proves the day-1 substrate works end-to-end.
#include <chrono>
#include <iostream>
#include "airt/ops/activation.h"
#include "airt/ops/elementwise.h"
#include "airt/ops/matmul.h"
#include "airt/tensor.h"

int main() {
    using airt::Tensor;
    using clock_t = std::chrono::high_resolution_clock;

    constexpr size_t batch = 32;
    constexpr size_t in_dim = 784;     // MNIST-shaped input
    constexpr size_t hidden = 256;
    constexpr size_t out_dim = 10;

    // Inputs and weights
    auto x  = Tensor<float>::random({batch, in_dim}, -0.5f, 0.5f, 7);
    auto W1 = Tensor<float>::random({in_dim, hidden}, -0.1f, 0.1f, 11);
    auto b1 = Tensor<float>::full({batch, hidden}, 0.01f);
    auto W2 = Tensor<float>::random({hidden, out_dim}, -0.1f, 0.1f, 13);
    auto b2 = Tensor<float>::full({batch, out_dim}, 0.0f);

    auto t0 = clock_t::now();
    auto h  = airt::ops::matmul(x, W1);
    h       = airt::ops::add(h, b1);
    h       = airt::ops::relu(h);
    auto y  = airt::ops::matmul(h, W2);
    y       = airt::ops::add(y, b2);
    auto t1 = clock_t::now();

    auto us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    std::cout << "── airt MLP forward pass ──────────────────────\n";
    std::cout << "  input    : " << x.shape()  << "\n";
    std::cout << "  hidden   : " << h.shape()  << " after ReLU\n";
    std::cout << "  logits   : " << y.shape()  << "\n";
    std::cout << "  forward  : " << us << " µs\n";
    std::cout << "  preview  : " << y << "\n";
    return 0;
}
