#include "Forge/ForgePasses.h"

#include "Forge/ForgeLiveness.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace forge {
namespace {

// Debug pass: a remark on every planned op with its lifetime, so lit tests can read the analysis.
struct PrintLivenessPass
    : PassWrapper<PrintLivenessPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrintLivenessPass)

  StringRef getArgument() const final { return "forge-print-liveness"; }
  StringRef getDescription() const final {
    return "Report the lifetime of every intermediate value as a remark";
  }

  void runOnOperation() override {
    FailureOr<FuncLiveness> live = analyzeLiveness(getOperation());
    if (failed(live))
      return signalPassFailure();
    for (const planner::Interval &iv : live->intervals)
      live->ops[iv.def]->emitRemark()
          << "live [" << iv.def << ", " << iv.last_use << "], "
          << live->graph.values[iv.value].size << " bytes";
  }
};

} // namespace

void registerForgePasses() { PassRegistration<PrintLivenessPass>(); }

} // namespace forge
