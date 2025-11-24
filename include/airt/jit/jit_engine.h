// airt/jit/jit_engine.h — wraps LLVM ORC JIT v2 (LLJIT).
//
// What it does:
//   1. Owns one LLJIT instance (the JIT runtime).
//   2. Accepts an LLVM IR string (or pre-built llvm::Module), parses it, adds
//      it to the JIT, exposes a typed function-pointer lookup.
//
// Why ORC v2 (LLJIT):
//   It's the modern, supported API. Earlier MCJIT is deprecated.
//
// Phase 7a (now):  hand-written IR strings.
// Phase 7b (next): programmatic IR generation via llvm::IRBuilder.
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>

namespace airt::jit {

class JitEngine {
public:
    JitEngine() {
        // Initialize the native target (one-time per process is fine).
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        llvm::InitializeNativeTargetAsmParser();

        // Build the JIT with aggressive backend codegen.
        auto jtmb = llvm::orc::JITTargetMachineBuilder::detectHost();
        if (!jtmb) {
            throw std::runtime_error("airt::jit: JITTargetMachineBuilder::detectHost: " +
                                     llvm::toString(jtmb.takeError()));
        }
        jtmb->setCodeGenOptLevel(llvm::CodeGenOptLevel::Aggressive);

        auto jit = llvm::orc::LLJITBuilder()
                       .setJITTargetMachineBuilder(std::move(*jtmb))
                       .create();
        if (!jit) {
            throw std::runtime_error("airt::jit::JitEngine: LLJIT create failed: " +
                                     llvm::toString(jit.takeError()));
        }
        jit_ = std::move(*jit);

        // Install an IR-level -O3 pipeline before codegen.
        // This unlocks the loop vectorizer + unrolling — the difference
        // between "naive triple-loop" and "SIMD-vectorized inner kernel".
        jit_->getIRTransformLayer().setTransform(
            [](llvm::orc::ThreadSafeModule TSM,
               llvm::orc::MaterializationResponsibility&)
                -> llvm::Expected<llvm::orc::ThreadSafeModule> {
                TSM.withModuleDo([](llvm::Module& M) {
                    llvm::PassBuilder PB;
                    llvm::LoopAnalysisManager LAM;
                    llvm::FunctionAnalysisManager FAM;
                    llvm::CGSCCAnalysisManager CGAM;
                    llvm::ModuleAnalysisManager MAM;
                    PB.registerModuleAnalyses(MAM);
                    PB.registerCGSCCAnalyses(CGAM);
                    PB.registerFunctionAnalyses(FAM);
                    PB.registerLoopAnalyses(LAM);
                    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
                    auto MPM = PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
                    MPM.run(M, MAM);
                });
                return std::move(TSM);
            });
    }

    JitEngine(const JitEngine&) = delete;
    JitEngine& operator=(const JitEngine&) = delete;
    JitEngine(JitEngine&&) noexcept = default;
    JitEngine& operator=(JitEngine&&) noexcept = default;

    /// Add a textual LLVM IR module to the JIT. Module is parsed and inserted.
    void add_ir(const std::string& ir_text) {
        llvm::SMDiagnostic err;
        auto buf = llvm::MemoryBuffer::getMemBuffer(ir_text);
        auto ctx = std::make_unique<llvm::LLVMContext>();
        auto mod = llvm::parseIR(buf->getMemBufferRef(), err, *ctx);
        if (!mod) {
            std::string msg;
            llvm::raw_string_ostream os(msg);
            err.print("airt::jit", os);
            throw std::runtime_error("airt::jit::JitEngine: IR parse failed: " + msg);
        }
        auto tsm = llvm::orc::ThreadSafeModule(std::move(mod), std::move(ctx));
        if (auto err = jit_->addIRModule(std::move(tsm))) {
            throw std::runtime_error("airt::jit::JitEngine: addIRModule failed: " +
                                     llvm::toString(std::move(err)));
        }
    }

    /// Look up a JIT-compiled symbol. `FnPtr` should be the full function-pointer
    /// type, e.g. `float(*)(float, float)`.
    template <typename FnPtr>
    [[nodiscard]] FnPtr lookup(const std::string& name) {
        auto sym = jit_->lookup(name);
        if (!sym) {
            throw std::runtime_error("airt::jit::JitEngine: symbol not found '" + name +
                                     "': " + llvm::toString(sym.takeError()));
        }
        return reinterpret_cast<FnPtr>(sym->getValue());
    }

private:
    std::unique_ptr<llvm::orc::LLJIT> jit_;
};

}  // namespace airt::jit
