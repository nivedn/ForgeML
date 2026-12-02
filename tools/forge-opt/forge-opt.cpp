#include "Forge/ForgeDialect.h"
#include "Forge/ForgePasses.h"
#include "Npu/NpuDialect.h"
#include "Npu/NpuPasses.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "log/forge_log.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include <chrono>
#include <mutex>
#include <unordered_map>

namespace {

// Logs every pass: the function it ran on, how long it took, and the op count before and after (a
// fusion or a lowering shows up as the number changing). A failed pass is logged at Error, and the
// diagnostic MLIR printed for it is the reason.
class LogPasses : public mlir::PassInstrumentation {
  struct Start {
    std::chrono::steady_clock::time_point at;
    int64_t ops;
  };
  std::mutex mutex_;
  std::unordered_map<mlir::Pass *, Start> started_;

  static int64_t countOps(mlir::Operation *op) {
    int64_t n = 0;
    op->walk([&](mlir::Operation *) { ++n; });
    return n;
  }
  static std::string where(mlir::Operation *op) {
    if (auto name = op->getAttrOfType<mlir::StringAttr>(mlir::SymbolTable::getSymbolAttrName()))
      return "@" + name.getValue().str();
    return op->getName().getStringRef().str();
  }
  static bool logged(mlir::Pass *pass) { return !pass->getArgument().empty(); } // not the pipeline adaptors

  void finish(mlir::Pass *pass, mlir::Operation *op, bool ok) {
    if (!logged(pass)) return;
    Start s;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      s = started_[pass];
      started_.erase(pass);
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.at).count();
    if (ok) {
      FORGE_LOG(Info, "pass") << pass->getArgument().str() << " on " << where(op) << " ok ops=" << s.ops << "->"
                              << countOps(op) << " seconds=" << forge_log::fixed(seconds, 6);
    } else {
      FORGE_LOG(Error, "pass") << pass->getArgument().str() << " on " << where(op) << " FAILED seconds="
                               << forge_log::fixed(seconds, 6) << " (the diagnostic above says why)";
    }
  }

public:
  void runBeforePass(mlir::Pass *pass, mlir::Operation *op) override {
    if (!logged(pass) || !forge_log::enabled(forge_log::Error)) return;
    FORGE_LOG(Debug, "pass") << pass->getArgument().str() << " on " << where(op) << " start";
    // the clock always (a failure is logged at the default level and says how long the pass ran), the
    // op count only when someone reads the info lines
    int64_t ops = forge_log::enabled(forge_log::Info) ? countOps(op) : 0;
    std::lock_guard<std::mutex> lock(mutex_);
    started_[pass] = {std::chrono::steady_clock::now(), ops};
  }
  void runAfterPass(mlir::Pass *pass, mlir::Operation *op) override {
    if (forge_log::enabled(forge_log::Info)) finish(pass, op, true);
  }
  void runAfterPassFailed(mlir::Pass *pass, mlir::Operation *op) override {
    if (forge_log::enabled(forge_log::Error)) finish(pass, op, false);
  }
};

} // namespace

int main(int argc, char **argv) {
  forge::registerForgePasses();
  npu::registerNpuPasses();
  mlir::DialectRegistry registry;
  registry.insert<forge::ForgeDialect, npu::NpuDialect, mlir::func::FuncDialect, mlir::arith::ArithDialect,
                  mlir::linalg::LinalgDialect, mlir::tensor::TensorDialect,
                  mlir::scf::SCFDialect, mlir::affine::AffineDialect, mlir::vector::VectorDialect, mlir::memref::MemRefDialect>();
  mlir::linalg::registerTilingInterfaceExternalModels(registry);
  mlir::tensor::registerTilingInterfaceExternalModels(registry);
  FORGE_LOG(Info, "forge-opt") << "start argv=" << forge_log::args(argc, argv);

  // MlirOptMain(argc, argv, ...) builds its own configuration; doing the same steps by hand is the way
  // to add the instrumentation to the pass manager it creates.
  auto [inputName, outputName] = mlir::registerAndParseCLIOptions(argc, argv, "Forge optimizer driver\n", registry);
  mlir::MlirOptMainConfig config = mlir::MlirOptMainConfig::createFromCLOptions();
  mlir::MlirOptMainConfig inner = config;
  config.setPassPipelineSetupFn([inner](mlir::PassManager &pm) {
    pm.addInstrumentation(std::make_unique<LogPasses>());
    return inner.setupPassPipeline(pm);
  });
  std::string error;
  auto input = mlir::openInputFile(inputName, &error);
  if (!input) {
    FORGE_LOG(Error, "forge-opt") << "cannot read input " << inputName << ": " << error;
    llvm::errs() << error << "\n";
    return 1;
  }
  auto output = mlir::openOutputFile(outputName, &error);
  if (!output) {
    FORGE_LOG(Error, "forge-opt") << "cannot write output " << outputName << ": " << error;
    llvm::errs() << error << "\n";
    return 1;
  }
  mlir::LogicalResult result = mlir::MlirOptMain(output->os(), std::move(input), registry, config);
  if (mlir::succeeded(result)) output->keep();
  FORGE_LOG(Info, "forge-opt") << (mlir::succeeded(result) ? "done ok" : "done FAILED");
  return mlir::asMainReturnCode(result);
}
