// airt/ops/elementwise.h — element-wise binary ops on tensors.
#pragma once

#include <stdexcept>
#include "airt/tensor.h"

namespace airt::ops {

namespace detail {
template <typename T, typename Fn>
inline Tensor<T> binary_op_(const Tensor<T>& a, const Tensor<T>& b, Fn fn) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("Shape mismatch: " + a.shape().str() +
                                    " vs " + b.shape().str() +
                                    " (broadcasting comes in week 2)");
    }
    Tensor<T> out(a.shape());
    const size_t n = a.size();
    const T* pa = a.data();
    const T* pb = b.data();
    T* po = out.data();
    for (size_t i = 0; i < n; ++i) po[i] = fn(pa[i], pb[i]);
    return out;
}
}  // namespace detail

template <typename T>
Tensor<T> add(const Tensor<T>& a, const Tensor<T>& b) {
    return detail::binary_op_(a, b, [](T x, T y) { return x + y; });
}

template <typename T>
Tensor<T> subtract(const Tensor<T>& a, const Tensor<T>& b) {
    return detail::binary_op_(a, b, [](T x, T y) { return x - y; });
}

template <typename T>
Tensor<T> multiply(const Tensor<T>& a, const Tensor<T>& b) {
    return detail::binary_op_(a, b, [](T x, T y) { return x * y; });
}

template <typename T>
Tensor<T> divide(const Tensor<T>& a, const Tensor<T>& b) {
    return detail::binary_op_(a, b, [](T x, T y) { return x / y; });
}

}  // namespace airt::ops
