// airt/op.h — abstract Op interface + concrete ops (matmul, add, relu, ...).
//
// Each Op knows:
//   - its name (for debug/printing/JIT pattern matching)
//   - how to infer the output shape from input shapes (cheap, no compute)
//   - how to evaluate itself given input tensors (the slow path)
//
// In week 7+ we add `lower_to_ir(IRBuilder&)` so the JIT can fuse them.
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "airt/ops/activation.h"
#include "airt/ops/elementwise.h"
#include "airt/ops/matmul.h"
#include "airt/tensor.h"

namespace airt {

class Op {
public:
    virtual ~Op() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual Shape infer_shape(const std::vector<Shape>& input_shapes) const = 0;
    [[nodiscard]] virtual Tensor<float> evaluate(
        const std::vector<const Tensor<float>*>& inputs) const = 0;
};

// ─── 2D matmul ──────────────────────────────────────────────────────────────
class MatMulOp final : public Op {
public:
    [[nodiscard]] std::string name() const override { return "matmul"; }
    [[nodiscard]] Shape infer_shape(const std::vector<Shape>& s) const override {
        if (s.size() != 2) throw std::invalid_argument("matmul: needs 2 inputs");
        if (s[0].ndim() != 2 || s[1].ndim() != 2)
            throw std::invalid_argument("matmul: needs 2D inputs");
        if (s[0][1] != s[1][0])
            throw std::invalid_argument("matmul: inner dim mismatch " + s[0].str() +
                                        " @ " + s[1].str());
        return Shape{s[0][0], s[1][1]};
    }
    [[nodiscard]] Tensor<float> evaluate(
        const std::vector<const Tensor<float>*>& in) const override {
        return ops::matmul(*in[0], *in[1]);
    }
};

// ─── Element-wise binary ops ────────────────────────────────────────────────
class AddOp final : public Op {
public:
    [[nodiscard]] std::string name() const override { return "add"; }
    [[nodiscard]] Shape infer_shape(const std::vector<Shape>& s) const override {
        if (s.size() != 2) throw std::invalid_argument("add: needs 2 inputs");
        if (s[0] != s[1]) throw std::invalid_argument("add: shape mismatch");
        return s[0];
    }
    [[nodiscard]] Tensor<float> evaluate(
        const std::vector<const Tensor<float>*>& in) const override {
        return ops::add(*in[0], *in[1]);
    }
};

class MultiplyOp final : public Op {
public:
    [[nodiscard]] std::string name() const override { return "multiply"; }
    [[nodiscard]] Shape infer_shape(const std::vector<Shape>& s) const override {
        if (s.size() != 2) throw std::invalid_argument("multiply: needs 2 inputs");
        if (s[0] != s[1]) throw std::invalid_argument("multiply: shape mismatch");
        return s[0];
    }
    [[nodiscard]] Tensor<float> evaluate(
        const std::vector<const Tensor<float>*>& in) const override {
        return ops::multiply(*in[0], *in[1]);
    }
};

// ─── Element-wise unary activations ─────────────────────────────────────────
class ReLUOp final : public Op {
public:
    [[nodiscard]] std::string name() const override { return "relu"; }
    [[nodiscard]] Shape infer_shape(const std::vector<Shape>& s) const override {
        if (s.size() != 1) throw std::invalid_argument("relu: needs 1 input");
        return s[0];
    }
    [[nodiscard]] Tensor<float> evaluate(
        const std::vector<const Tensor<float>*>& in) const override {
        return ops::relu(*in[0]);
    }
};

class SigmoidOp final : public Op {
public:
    [[nodiscard]] std::string name() const override { return "sigmoid"; }
    [[nodiscard]] Shape infer_shape(const std::vector<Shape>& s) const override {
        if (s.size() != 1) throw std::invalid_argument("sigmoid: needs 1 input");
        return s[0];
    }
    [[nodiscard]] Tensor<float> evaluate(
        const std::vector<const Tensor<float>*>& in) const override {
        return ops::sigmoid(*in[0]);
    }
};

class TanhOp final : public Op {
public:
    [[nodiscard]] std::string name() const override { return "tanh"; }
    [[nodiscard]] Shape infer_shape(const std::vector<Shape>& s) const override {
        if (s.size() != 1) throw std::invalid_argument("tanh: needs 1 input");
        return s[0];
    }
    [[nodiscard]] Tensor<float> evaluate(
        const std::vector<const Tensor<float>*>& in) const override {
        return ops::tanh_op(*in[0]);
    }
};

}  // namespace airt
