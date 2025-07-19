// airt/ops/activation.h — element-wise activation functions.
#pragma once

#include <cmath>
#include "airt/tensor.h"

namespace airt::ops {

namespace detail {
template <typename T, typename Fn>
inline Tensor<T> unary_op_(const Tensor<T>& x, Fn fn) {
    Tensor<T> out(x.shape());
    const size_t n = x.size();
    const T* px = x.data();
    T* po = out.data();
    for (size_t i = 0; i < n; ++i) po[i] = fn(px[i]);
    return out;
}
}  // namespace detail

template <typename T>
Tensor<T> relu(const Tensor<T>& x) {
    return detail::unary_op_(x, [](T v) { return v > T{0} ? v : T{0}; });
}

template <typename T>
Tensor<T> sigmoid(const Tensor<T>& x) {
    return detail::unary_op_(x, [](T v) { return T{1} / (T{1} + std::exp(-v)); });
}

template <typename T>
Tensor<T> tanh_op(const Tensor<T>& x) {
    return detail::unary_op_(x, [](T v) { return std::tanh(v); });
}

}  // namespace airt::ops
