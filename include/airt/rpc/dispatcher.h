// airt/rpc/dispatcher.h — server-side op execution.
//
// Builds an Op by name, runs it on the supplied input tensors, returns the
// output tensor. This is the worker's "what do I do with this RPC" logic.
#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "airt/io.h"
#include "airt/op.h"
#include "airt/rpc/socket.h"
#include "airt/rpc/wire.h"
#include "airt/tensor.h"

namespace airt::rpc {

[[nodiscard]] inline std::unique_ptr<Op> make_op(const std::string& name) {
    if (name == "matmul")   return std::make_unique<MatMulOp>();
    if (name == "add")      return std::make_unique<AddOp>();
    if (name == "multiply") return std::make_unique<MultiplyOp>();
    if (name == "relu")     return std::make_unique<ReLUOp>();
    if (name == "sigmoid")  return std::make_unique<SigmoidOp>();
    if (name == "tanh")     return std::make_unique<TanhOp>();
    throw std::invalid_argument("airt::rpc::make_op: unknown op '" + name + "'");
}

/// Encode an ExecReq payload (op_name + N input tensors).
[[nodiscard]] inline std::vector<char> encode_exec_req(
    const std::string& op_name, const std::vector<const Tensor<float>*>& inputs) {
    std::vector<char> buf;
    auto append = [&](const void* p, size_t n) {
        const auto* c = static_cast<const char*>(p);
        buf.insert(buf.end(), c, c + n);
    };

    uint32_t name_len = static_cast<uint32_t>(op_name.size());
    append(&name_len, 4);
    append(op_name.data(), name_len);
    uint32_t n_inputs = static_cast<uint32_t>(inputs.size());
    append(&n_inputs, 4);
    for (const auto* t : inputs) {
        auto bytes = io::serialize_tensor(*t);
        uint64_t len = bytes.size();
        append(&len, 8);
        append(bytes.data(), bytes.size());
    }
    return buf;
}

/// Decode an ExecReq payload — parses op_name + tensors.
struct ExecReq {
    std::string op_name;
    std::vector<Tensor<float>> inputs;
};

[[nodiscard]] inline ExecReq decode_exec_req(const std::vector<char>& payload) {
    ExecReq req;
    size_t off = 0;
    auto read = [&](void* dst, size_t n) {
        if (off + n > payload.size()) throw std::runtime_error("decode_exec_req: truncated");
        std::memcpy(dst, payload.data() + off, n);
        off += n;
    };
    uint32_t name_len = 0;
    read(&name_len, 4);
    req.op_name.assign(payload.data() + off, name_len);
    off += name_len;
    uint32_t n_inputs = 0;
    read(&n_inputs, 4);
    for (uint32_t i = 0; i < n_inputs; ++i) {
        uint64_t tlen = 0;
        read(&tlen, 8);
        if (off + tlen > payload.size()) throw std::runtime_error("decode_exec_req: tensor truncated");
        req.inputs.push_back(io::deserialize_tensor(payload.data() + off, tlen));
        off += tlen;
    }
    return req;
}

/// Run one op on a worker. Returns the output tensor.
[[nodiscard]] inline Tensor<float> dispatch_exec(const ExecReq& req) {
    auto op = make_op(req.op_name);
    std::vector<const Tensor<float>*> ptrs;
    ptrs.reserve(req.inputs.size());
    for (const auto& t : req.inputs) ptrs.push_back(&t);
    return op->evaluate(ptrs);
}

}  // namespace airt::rpc
