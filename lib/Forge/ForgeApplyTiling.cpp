// Turns the forge.tile attribute on a linalg.matmul into loops, with upstream's tiling through
// TilingInterface. See docs/tiling-design.md.

#include "Forge/ForgePasses.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

// A tile as big as its dimension needs no loop. Size 0 is how upstream says "do not tile".
int64_t loopSize(int64_t tile, int64_t dim) { return tile >= dim ? 0 : tile; }

// The elementwise ops that follow the matmul and must run once its result is complete (the relu
// of a linear): single-use, all-parallel generics that read the result and give the same type.
SmallVector<Operation *> epilogueOf(linalg::MatmulOp matmul) {
  SmallVector<Operation *> chain;
  Operation *last = matmul;
  while (last->getResult(0).hasOneUse()) {
    auto next = dyn_cast<linalg::GenericOp>(*last->getResult(0).getUsers().begin());
    if (!next || next.getNumDpsInputs() != 1 || next.getNumResults() != 1 ||
        next.getNumParallelLoops() != next.getNumLoops() ||
        next.getResult(0).getType() != matmul.getResult(0).getType() ||
        !next.getMatchingIndexingMap(next.getDpsInputOperand(0)).isIdentity())
      break;
    chain.push_back(next);
    last = next;
  }
  return chain;
}

// Tiles one matmul. The loops over M and N go around the matmul, the bias it accumulates onto and
// the relu after it; the loop over K goes around the matmul alone, so the relu sees the finished
// sum of its tile and never a partial one.
LogicalResult tileMatmul(IRRewriter &rewriter, linalg::MatmulOp matmul, ArrayRef<int64_t> tile) {
  auto result = cast<RankedTensorType>(matmul.getResult(0).getType());
  int64_t k = cast<RankedTensorType>(matmul.getDpsInputOperand(0)->get().getType()).getDimSize(1);
  int64_t tm = loopSize(tile[0], result.getDimSize(0));
  int64_t tn = loopSize(tile[1], result.getDimSize(1));
  int64_t tk = loopSize(tile[2], k);
  MLIRContext *ctx = rewriter.getContext();

  SmallVector<Operation *> epilogue = epilogueOf(matmul);
  linalg::MatmulOp inner = matmul;

  if (tm || tn) {
    Operation *anchor = epilogue.empty() ? matmul.getOperation() : epilogue.back();
    SmallVector<int64_t> sizes = {tm, tn};
    if (anchor == matmul.getOperation())
      sizes.push_back(0); // the K loop is added below
    scf::SCFTileAndFuseOptions options;
    options.tilingOptions.setTileSizes(getAsIndexOpFoldResult(ctx, sizes));
    // Fuse the matmul, the relu and whatever the matmul accumulates onto. A producer of an input
    // (the transposed weight, the im2col matrix) stays outside: fused, it would be recomputed
    // for every tile.
    options.setFusionControlFn(
        [&](tensor::ExtractSliceOp, OpResult producer,
            bool isDestination) -> std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> {
          Operation *owner = producer.getOwner();
          if (isDestination || owner == matmul.getOperation() || llvm::is_contained(epilogue, owner))
            return scf::SCFTileAndFuseOptions::ControlFnResult{};
          return std::nullopt;
        });

    rewriter.setInsertionPoint(anchor);
    FailureOr<scf::SCFTileAndFuseResult> tiled = scf::tileConsumerAndFuseProducersUsingSCF(
        rewriter, cast<TilingInterface>(anchor), options);
    if (failed(tiled))
      return failure();
    for (auto [original, replacement] : tiled->replacements)
      rewriter.replaceAllUsesWith(original, replacement);

    inner = nullptr;
    for (Operation *op : tiled->tiledAndFusedOps)
      if (auto m = dyn_cast<linalg::MatmulOp>(op))
        inner = m;
    if (!inner)
      return failure();
  }

  if (tk) {
    scf::SCFTilingOptions options;
    options.setTileSizes(getAsIndexOpFoldResult(ctx, ArrayRef<int64_t>{0, 0, tk}));
    rewriter.setInsertionPoint(inner);
    FailureOr<scf::SCFTilingResult> tiled =
        scf::tileUsingSCF(rewriter, cast<TilingInterface>(inner.getOperation()), options);
    if (failed(tiled))
      return failure();
    rewriter.replaceOp(inner, tiled->replacements);
  }
  return success();
}

struct ApplyTilingPass : PassWrapper<ApplyTilingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ApplyTilingPass)

  StringRef getArgument() const final { return "forge-apply-tiling"; }
  StringRef getDescription() const final {
    return "Turn the forge.tile attribute of every linalg.matmul into scf.for loops";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect, linalg::LinalgDialect,
                    scf::SCFDialect, tensor::TensorDialect>();
  }

  void runOnOperation() override {
    SmallVector<std::pair<linalg::MatmulOp, SmallVector<int64_t>>> work;
    getOperation().walk([&](linalg::MatmulOp matmul) {
      auto tile = matmul->getDiscardableAttr("forge.tile");
      if (auto sizes = dyn_cast_or_null<DenseI64ArrayAttr>(tile)) {
        work.push_back({matmul, SmallVector<int64_t>(sizes.asArrayRef())});
        // the attribute is consumed, so a second run finds nothing to do, and the tiled
        // copies of the op do not inherit it
        matmul->removeDiscardableAttr("forge.tile");
        matmul->removeDiscardableAttr("forge.tile_bytes");
      }
    });

    IRRewriter rewriter(&getContext());
    for (auto &[matmul, tile] : work)
      if (tile.size() != 3 || failed(tileMatmul(rewriter, matmul, tile)))
        return signalPassFailure();

    // The untiled ops the loops replaced are dead now.
    RewritePatternSet none(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(none))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> forge::createApplyTilingPass() { return std::make_unique<ApplyTilingPass>(); }
