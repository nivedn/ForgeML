// Vectorizes the linalg ops that --forge-apply-tiling marked with their vector sizes, using
// upstream's linalg vectorizer. See docs/tiling-design.md.

#include "Forge/ForgePasses.h"
#include "log/forge_log.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

// matmul -> vector.contract on transfer_read of the tile; an elementwise op -> arithmetic on
// vectors. A dimension that is dynamic (the slice of a partial tile) is masked: the vector has
// the size of the full tile, and the mask says how much of it is real.
struct VectorizePass : PassWrapper<VectorizePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorizePass)

  StringRef getArgument() const final { return "forge-vectorize"; }
  StringRef getDescription() const final {
    return "Vectorize the linalg ops that --forge-apply-tiling gave vector sizes";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect, tensor::TensorDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    SmallVector<std::pair<Operation *, SmallVector<int64_t>>> work;
    getOperation().walk([&](linalg::LinalgOp op) {
      auto sizes = dyn_cast_or_null<DenseI64ArrayAttr>(
          op->getDiscardableAttr("forge.vector_sizes"));
      if (!sizes)
        return;
      work.push_back({op.getOperation(), SmallVector<int64_t>(sizes.asArrayRef())});
      op->removeDiscardableAttr("forge.vector_sizes"); // consumed, so a second run does nothing
    });

    IRRewriter rewriter(&getContext());
    for (auto &[op, sizes] : work) {
      rewriter.setInsertionPoint(op);
      FailureOr<linalg::VectorizationResult> result = linalg::vectorize(
          rewriter, op, sizes, /*inputScalableVecDims=*/SmallVector<bool>(sizes.size(), false));
      FORGE_LOG(Info, "vectorize") << op->getName().getStringRef().str() << " vector_sizes=" << sizes.size()
                                   << (failed(result) ? " FAILED" : " ok");
      if (failed(result)) {
        op->emitError("could not vectorize with vector sizes ")
            << DenseI64ArrayAttr::get(&getContext(), sizes);
        return signalPassFailure();
      }
      rewriter.replaceOp(op, result->replacements);
    }

    // The matmul comes out as a contraction of A and B read with broadcasts (3-D vectors).
    // Expose the broadcasts, then fold them into the contract's indexing maps, leaving the
    // contraction of two matrices that it is. (A masked matmul first becomes a multiplication
    // and a reduction; the same patterns put it back together.)
    RewritePatternSet patterns(&getContext());
    for (Dialect *dialect : getContext().getLoadedDialects())
      dialect->getCanonicalizationPatterns(patterns);
    for (RegisteredOperationName name : getContext().getRegisteredOperations())
      name.getCanonicalizationPatterns(patterns, &getContext());
    vector::populateVectorTransferPermutationMapLoweringPatterns(patterns);
    vector::populateVectorReductionToContractPatterns(patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> forge::createVectorizePass() { return std::make_unique<VectorizePass>(); }
