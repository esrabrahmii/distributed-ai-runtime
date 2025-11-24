// JIT smoke test — only built when LLVM is available.
#if AIRT_HAVE_LLVM

#include <gtest/gtest.h>
#include <string>
#include "airt/jit/jit_engine.h"

TEST(Jit, CompilesAndCallsHandwrittenIR) {
    using FnType = float (*)(float, float);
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
    EXPECT_FLOAT_EQ(fn(1.0f, 2.0f), 6.0f);
    EXPECT_FLOAT_EQ(fn(3.0f, 4.0f), 14.0f);
    EXPECT_FLOAT_EQ(fn(-1.0f, 0.5f), -1.0f);
}

TEST(Jit, BadIRThrows) {
    airt::jit::JitEngine jit;
    EXPECT_THROW(jit.add_ir("this is not valid LLVM IR at all"), std::runtime_error);
}

TEST(Jit, MissingSymbolThrows) {
    airt::jit::JitEngine jit;
    EXPECT_THROW({ (void)jit.lookup<int (*)()>("definitely_not_defined"); }, std::runtime_error);
}

#else  // !AIRT_HAVE_LLVM

#include <gtest/gtest.h>
TEST(Jit, BuildWithoutLLVM) { GTEST_SKIP() << "LLVM not enabled"; }

#endif
