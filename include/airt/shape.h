// airt/shape.h — multi-dimensional shape with stride helpers.
#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace airt {

class Shape {
public:
    Shape() = default;
    Shape(std::initializer_list<size_t> dims) : dims_(dims) {}
    explicit Shape(std::vector<size_t> dims) : dims_(std::move(dims)) {}

    [[nodiscard]] size_t ndim() const noexcept { return dims_.size(); }

    [[nodiscard]] size_t numel() const noexcept {
        if (dims_.empty()) return 0;
        return std::accumulate(dims_.begin(), dims_.end(),
                               size_t{1}, std::multiplies<>{});
    }

    [[nodiscard]] size_t operator[](size_t i) const {
        if (i >= dims_.size()) {
            throw std::out_of_range("Shape index " + std::to_string(i) +
                                    " out of range for ndim=" +
                                    std::to_string(dims_.size()));
        }
        return dims_[i];
    }

    [[nodiscard]] const std::vector<size_t>& dims() const noexcept { return dims_; }

    [[nodiscard]] bool empty() const noexcept { return dims_.empty(); }

    bool operator==(const Shape& other) const noexcept = default;

    /// Row-major contiguous strides (in element counts, not bytes).
    [[nodiscard]] std::vector<size_t> strides() const {
        std::vector<size_t> s(dims_.size());
        if (dims_.empty()) return s;
        s.back() = 1;
        for (size_t i = dims_.size() - 1; i > 0; --i) {
            s[i - 1] = s[i] * dims_[i];
        }
        return s;
    }

    [[nodiscard]] std::string str() const {
        std::string out = "(";
        for (size_t i = 0; i < dims_.size(); ++i) {
            out += std::to_string(dims_[i]);
            if (i + 1 < dims_.size()) out += ",";
        }
        out += ")";
        return out;
    }

private:
    std::vector<size_t> dims_;
};

inline std::ostream& operator<<(std::ostream& os, const Shape& s) {
    return os << s.str();
}

}  // namespace airt
