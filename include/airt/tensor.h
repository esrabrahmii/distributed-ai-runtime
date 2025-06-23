// airt/tensor.h — N-dimensional tensor with row-major contiguous storage.
//
// Day-1 design choices:
//   - Storage is std::vector<T> for safety/simplicity.
//     We'll swap to a custom aligned allocator in week 2 for SIMD-friendly matmul.
//   - Errors throw std::invalid_argument / std::out_of_range — we'll add a
//     Result<T,Error> wrapper in week 1.
//   - 1D and 2D element access only on day 1 (extends to N-D when we add views).
#pragma once

#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "airt/shape.h"

namespace airt {

template <typename T>
class Tensor {
public:
    using value_type = T;

    // ─── Construction ────────────────────────────────────────────────────────
    Tensor() = default;

    explicit Tensor(Shape shape) : shape_(std::move(shape)) { data_.resize(shape_.numel()); }

    Tensor(Shape shape, std::initializer_list<T> values) : shape_(std::move(shape)) {
        if (values.size() != shape_.numel()) {
            throw std::invalid_argument(
                "Tensor init list size " + std::to_string(values.size()) +
                " does not match shape numel " + std::to_string(shape_.numel()));
        }
        data_.assign(values.begin(), values.end());
    }

    // ─── Factories ───────────────────────────────────────────────────────────
    static Tensor zeros(Shape shape) {
        Tensor t(std::move(shape));
        std::fill(t.data_.begin(), t.data_.end(), T{});
        return t;
    }

    static Tensor ones(Shape shape) {
        Tensor t(std::move(shape));
        std::fill(t.data_.begin(), t.data_.end(), T{1});
        return t;
    }

    static Tensor full(Shape shape, T value) {
        Tensor t(std::move(shape));
        std::fill(t.data_.begin(), t.data_.end(), value);
        return t;
    }

    static Tensor eye(size_t n) {
        Tensor t(Shape{n, n});
        for (size_t i = 0; i < n; ++i) t(i, i) = T{1};
        return t;
    }

    static Tensor random(Shape shape, T min = T{0}, T max = T{1}, uint64_t seed = 42) {
        Tensor t(std::move(shape));
        std::mt19937_64 rng(seed);
        if constexpr (std::is_floating_point_v<T>) {
            std::uniform_real_distribution<T> dist(min, max);
            for (auto& v : t.data_) v = dist(rng);
        } else {
            std::uniform_int_distribution<T> dist(min, max);
            for (auto& v : t.data_) v = dist(rng);
        }
        return t;
    }

    // ─── Accessors ───────────────────────────────────────────────────────────
    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] size_t ndim() const noexcept { return shape_.ndim(); }
    [[nodiscard]] T* data() noexcept { return data_.data(); }
    [[nodiscard]] const T* data() const noexcept { return data_.data(); }

    // Element access (1D and 2D on day 1)
    T& operator()(size_t i) {
        check_ndim_(1);
        return data_[i];
    }
    const T& operator()(size_t i) const {
        check_ndim_(1);
        return data_[i];
    }

    T& operator()(size_t i, size_t j) {
        check_ndim_(2);
        return data_[i * shape_[1] + j];
    }
    const T& operator()(size_t i, size_t j) const {
        check_ndim_(2);
        return data_[i * shape_[1] + j];
    }

    // ─── Comparison ──────────────────────────────────────────────────────────
    bool equals(const Tensor& other, T tol = T{1e-6}) const {
        if (shape_ != other.shape_) return false;
        for (size_t i = 0; i < data_.size(); ++i) {
            T d = data_[i] - other.data_[i];
            if (d > tol || d < -tol) return false;
        }
        return true;
    }

private:
    void check_ndim_(size_t expected) const {
        if (shape_.ndim() != expected) {
            throw std::invalid_argument("Tensor ndim mismatch: expected " +
                                        std::to_string(expected) + ", got " +
                                        std::to_string(shape_.ndim()));
        }
    }

    Shape shape_;
    std::vector<T> data_;
};

template <typename T>
std::ostream& operator<<(std::ostream& os, const Tensor<T>& t) {
    os << "Tensor" << t.shape() << "[";
    const size_t n = std::min<size_t>(t.size(), 8);
    for (size_t i = 0; i < n; ++i) {
        if (i) os << ", ";
        os << t.data()[i];
    }
    if (t.size() > n) os << ", ...";
    os << "]";
    return os;
}

}  // namespace airt
