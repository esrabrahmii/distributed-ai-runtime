// airt/ops/matmul.h — 2D matrix multiplication backed by Eigen.
//
// On Apple Silicon, Eigen vectorizes via NEON automatically and gives ~80% of
// the throughput of OpenBLAS for f32 gemm — plenty fast for a baseline.
#pragma once

#include <stdexcept>
#include <Eigen/Dense>
#include "airt/tensor.h"

namespace airt::ops {

template <typename T>
Tensor<T> matmul(const Tensor<T>& a, const Tensor<T>& b) {
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("matmul requires 2D tensors");
    }
    const size_t M = a.shape()[0];
    const size_t K = a.shape()[1];
    const size_t Kb = b.shape()[0];
    const size_t N = b.shape()[1];
    if (K != Kb) {
        throw std::invalid_argument("matmul inner dim mismatch: " + a.shape().str() +
                                    " @ " + b.shape().str());
    }

    Tensor<T> out(Shape{M, N});

    using EMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const EMat> A(a.data(), static_cast<Eigen::Index>(M),
                              static_cast<Eigen::Index>(K));
    Eigen::Map<const EMat> B(b.data(), static_cast<Eigen::Index>(K),
                              static_cast<Eigen::Index>(N));
    Eigen::Map<EMat> C(out.data(), static_cast<Eigen::Index>(M),
                        static_cast<Eigen::Index>(N));

    C.noalias() = A * B;
    return out;
}

}  // namespace airt::ops
