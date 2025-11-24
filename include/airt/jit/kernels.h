// airt/jit/kernels.h — generators for LLVM IR of fused kernels.
//
// We produce textual LLVM IR (string templates) and feed it to the JIT.
// Text-based IR generation is simpler than the IRBuilder C++ API, just as
// real, and lets us *show the IR* in the demo — which is interview gold.
//
// Phase 7b ships ONE kernel:
//   linear_relu : out[i,j] = max(0, sum_k(x[i,k] * W[k,j]) + b[i,j])
//
// More patterns (linear, gelu, layernorm, attention) drop in as more
// templates here.
#pragma once

#include <cstdint>
#include <string>

namespace airt::jit {

/// Function pointer type the JIT produces for the fused linear+relu kernel.
using LinearReluFn = void (*)(const float* x, const float* W, const float* b,
                              float* out, int64_t M, int64_t K, int64_t N);

/// Hand-written-but-template-named LLVM IR for the fused matmul+bias+relu
/// kernel. The function name is parameterized so multiple specializations can
/// coexist in the same JIT module.
[[nodiscard]] inline std::string linear_relu_ir(const std::string& fn_name) {
    return std::string(R"LLVM(
define void @)LLVM") + fn_name + R"LLVM((ptr noalias %x, ptr noalias %W, ptr noalias %b, ptr noalias %out, i64 %M, i64 %K, i64 %N) {
entry:
  br label %loop_i

loop_i:
  %i = phi i64 [0, %entry], [%i_next, %loop_i_inc]
  %i_cond = icmp slt i64 %i, %M
  br i1 %i_cond, label %loop_j_init, label %exit

loop_j_init:
  br label %loop_j

loop_j:
  %j = phi i64 [0, %loop_j_init], [%j_next, %loop_j_inc]
  %j_cond = icmp slt i64 %j, %N
  br i1 %j_cond, label %loop_k_init, label %loop_i_inc

loop_k_init:
  br label %loop_k

loop_k:
  %k    = phi i64   [0,  %loop_k_init], [%k_next,   %loop_k_body]
  %acc  = phi float [0.0, %loop_k_init], [%acc_new, %loop_k_body]
  %k_cond = icmp slt i64 %k, %K
  br i1 %k_cond, label %loop_k_body, label %loop_k_exit

loop_k_body:
  ; x[i*K + k]
  %iK    = mul i64 %i, %K
  %x_idx = add i64 %iK, %k
  %x_ptr = getelementptr float, ptr %x, i64 %x_idx
  %x_val = load float, ptr %x_ptr

  ; W[k*N + j]
  %kN    = mul i64 %k, %N
  %W_idx = add i64 %kN, %j
  %W_ptr = getelementptr float, ptr %W, i64 %W_idx
  %W_val = load float, ptr %W_ptr

  %prod    = fmul float %x_val, %W_val
  %acc_new = fadd float %acc, %prod
  %k_next  = add i64 %k, 1
  br label %loop_k

loop_k_exit:
  ; out[i*N + j] = relu(acc + b[i*N + j])
  %iN     = mul i64 %i, %N
  %ij_idx = add i64 %iN, %j
  %b_ptr  = getelementptr float, ptr %b,   i64 %ij_idx
  %b_val  = load float, ptr %b_ptr
  %biased = fadd float %acc, %b_val
  %is_pos = fcmp ogt float %biased, 0.000000e+00
  %relu_v = select i1 %is_pos, float %biased, float 0.000000e+00
  %o_ptr  = getelementptr float, ptr %out, i64 %ij_idx
  store float %relu_v, ptr %o_ptr
  br label %loop_j_inc

loop_j_inc:
  %j_next = add i64 %j, 1
  br label %loop_j

loop_i_inc:
  %i_next = add i64 %i, 1
  br label %loop_i

exit:
  ret void
}
)LLVM";
}

}  // namespace airt::jit
