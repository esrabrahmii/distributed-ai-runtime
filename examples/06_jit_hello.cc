// examples/06_jit_hello.cc — first JIT phase: prove LLVM ORC compiles &
// executes hand-written IR end-to-end.
//
// We define a function `add_then_double` in textual LLVM IR, hand it to the
// JitEngine, look up its address, and call it as a regular C function pointer.
//
// In phase 7b we replace the hand-written IR with IR programmatically built
// by llvm::IRBuilder, generated from a pattern-match over the Graph DAG.
#include <iostream>

#include "airt/jit/jit_engine.h"

int main() {
    using FnType = float (*)(float, float);

    // Hand-written LLVM IR — a tiny function: f(a, b) = (a + b) * 2.0
    const std::string ir = R"LLVM(
define float @add_then_double(float %a, float %b) {
entry:
  %sum = fadd float %a, %b
  %out = fmul float %sum, 2.000000e+00
  ret float %out
}
)LLVM";

    airt::jit::JitEngine jit;
    jit.add_ir(ir);
    auto* fn = jit.lookup<FnType>("add_then_double");

    std::cout << "── LLVM ORC JIT — hello world ────────────────\n";
    std::cout << "  IR (handwritten):\n";
    std::cout << "    define float @add_then_double(float %a, float %b)\n";
    std::cout << "      %sum = fadd float %a, %b\n";
    std::cout << "      %out = fmul float %sum, 2.0\n";
    std::cout << "      ret float %out\n\n";

    std::cout << "  Calling JIT-compiled fn:\n";
    for (auto [a, b] : std::initializer_list<std::pair<float, float>>{{1, 2}, {3, 4}, {-1, 0.5}}) {
        std::cout << "    add_then_double(" << a << ", " << b << ") = " << fn(a, b) << "\n";
    }
    std::cout << "\n  ✓ LLVM toolchain works — phase 7b can build on this.\n";
    return 0;
}
