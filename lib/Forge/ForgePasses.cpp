#include "Forge/ForgePasses.h"

#include "Forge/ForgeLiveness.h"
#include "Forge/ForgeOps.h"
#include "memory_planner/check.h"
#include "memory_planner/tile.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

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

// Plans the arena with the greedy-by-size allocator and records the result on the IR:
// forge.offset and forge.size on every planned op, forge.arena_size and
// forge.arena_alignment on the function. Weights and arguments stay outside the arena.
struct MemoryPlanPass : PassWrapper<MemoryPlanPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MemoryPlanPass)

  // Options are not copyable, so the pass needs its own copy constructor.
  MemoryPlanPass() = default;
  MemoryPlanPass(const MemoryPlanPass &other) : PassWrapper(other) {}

  Option<int64_t> alignment{*this, "alignment",
                            llvm::cl::desc("Byte alignment of every buffer offset"),
                            llvm::cl::init(64)};

  StringRef getArgument() const final { return "forge-memory-plan"; }
  StringRef getDescription() const final {
    return "Assign every intermediate value an offset in one shared arena";
  }

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    if (alignment < 1) {
      fn.emitError("alignment must be at least 1");
      return signalPassFailure();
    }
    FailureOr<FuncLiveness> live = analyzeLiveness(fn);
    if (failed(live))
      return signalPassFailure();

    planner::Plan plan = planner::plan_greedy(live->graph, alignment);
    // Safety net: never hand out a plan whose live buffers overlap.
    std::string problem = planner::check_plan(live->graph, plan, alignment);
    if (!problem.empty()) {
      fn.emitError("internal error, invalid memory plan: ") << problem;
      return signalPassFailure();
    }

    Builder b(fn.getContext());
    for (const planner::Interval &iv : live->intervals) {
      Operation *op = live->ops[iv.def];
      op->setAttr("forge.offset", b.getI64IntegerAttr(plan.offset[iv.value]));
      op->setAttr("forge.size", b.getI64IntegerAttr(live->graph.values[iv.value].size));
    }
    fn->setAttr("forge.arena_size", b.getI64IntegerAttr(plan.peak));
    fn->setAttr("forge.arena_alignment", b.getI64IntegerAttr(alignment));

    fn.emitRemark() << "arena " << plan.peak << " bytes (no reuse "
                    << planner::total_size(live->graph, alignment) << ", lower bound "
                    << planner::lower_bound(live->graph, alignment) << ")";
  }
};

// add(matmul(x, w), bias) -> linear(x, w, bias). The matmul must have no other user, or
// it would still have to run and nothing is saved. shortcut: only add(matmul, bias), not
// the commuted add(bias, matmul); extend when an importer emits that form.
struct FuseMatmulAdd : OpRewritePattern<AddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp add, PatternRewriter &rewriter) const override {
    auto matmul = add.getLhs().getDefiningOp<MatmulOp>();
    if (!matmul || !matmul.getResult().hasOneUse())
      return failure();
    // The bias must be a vector of length N, which is what forge.linear takes.
    auto bias = dyn_cast<RankedTensorType>(add.getRhs().getType());
    auto out = dyn_cast<RankedTensorType>(matmul.getResult().getType());
    if (!bias || !out || bias.getRank() != 1 || bias.getDimSize(0) != out.getShape().back())
      return failure();
    rewriter.replaceOpWithNewOp<LinearOp>(add, add.getResult().getType(), matmul.getLhs(),
                                          matmul.getRhs(), add.getRhs(), /*relu=*/UnitAttr());
    rewriter.eraseOp(matmul);
    return success();
  }
};

// relu(linear(...)) -> linear(...) {relu}. The linear result must have no other user:
// they would otherwise start seeing relu'd values.
struct FuseLinearRelu : OpRewritePattern<ReluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ReluOp relu, PatternRewriter &rewriter) const override {
    auto linear = relu.getInput().getDefiningOp<LinearOp>();
    if (!linear || !linear.getResult().hasOneUse())
      return failure();
    rewriter.modifyOpInPlace(linear, [&] { linear.setRelu(true); });
    rewriter.replaceOp(relu, linear.getResult());
    return success();
  }
};

// Fuses matmul + bias add (+ relu) into forge.linear.
struct FusePass : PassWrapper<FusePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FusePass)

  StringRef getArgument() const final { return "forge-fuse"; }
  StringRef getDescription() const final {
    return "Fuse matmul + add (+ relu) into forge.linear";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FuseMatmulAdd, FuseLinearRelu>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

// Picks a tile for every forge.linear and forge.matmul from the memory limits and records it:
// forge.tile = [Tm, Tn, Tk] and forge.tile_bytes = [staged, accumulator]. No loops are emitted.
struct TilePass : PassWrapper<TilePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TilePass)

  // Options are not copyable, so the pass needs its own copy constructor.
  TilePass() = default;
  TilePass(const TilePass &other) : PassWrapper(other) {}

  Option<int64_t> budget{*this, "budget", llvm::cl::desc("Bytes of staged input slices"),
                         llvm::cl::init(planner::TileConfig().budget)};
  Option<int64_t> accBudget{*this, "acc-budget",
                            llvm::cl::desc("Bytes of fp32 accumulator tile"),
                            llvm::cl::init(planner::TileConfig().acc_budget)};
  Option<int64_t> stages{*this, "stages", llvm::cl::desc("Input slices kept in flight"),
                         llvm::cl::init(planner::TileConfig().stages)};

  StringRef getArgument() const final { return "forge-tile"; }
  StringRef getDescription() const final {
    return "Choose tile sizes for matmul-like ops from a memory budget";
  }

  // `lhs` is [..., M, K] and `rhs` is [K, N]; leading dimensions of lhs fold into M.
  LogicalResult tileOp(Operation *op, Value lhs, Value rhs) {
    auto in = cast<RankedTensorType>(lhs.getType());
    auto weight = cast<RankedTensorType>(rhs.getType());
    if (!in.hasStaticShape() || !weight.hasStaticShape() || !in.getElementType().isIntOrFloat())
      return op->emitError("tiling needs static shapes, got ") << in << " and " << weight;
    int64_t M = 1;
    for (int64_t d : in.getShape().drop_back())
      M *= d;
    int64_t elem = (in.getElementType().getIntOrFloatBitWidth() + 7) / 8;

    planner::TileConfig config;
    config.budget = budget;
    config.acc_budget = accBudget;
    config.stages = stages;
    planner::Tile tile;
    std::string error;
    if (!planner::choose_tile(M, weight.getDimSize(1), in.getShape().back(), elem, config, tile,
                              error))
      return op->emitError(error);

    Builder b(op->getContext());
    op->setAttr("forge.tile", b.getDenseI64ArrayAttr({tile.m, tile.n, tile.k}));
    op->setAttr("forge.tile_bytes", b.getDenseI64ArrayAttr({tile.staged_bytes, tile.acc_bytes}));
    return success();
  }

  void runOnOperation() override {
    WalkResult result = getOperation().walk([&](Operation *op) {
      LogicalResult r = success();
      if (auto linear = dyn_cast<LinearOp>(op))
        r = tileOp(op, linear.getInput(), linear.getWeight());
      else if (auto matmul = dyn_cast<MatmulOp>(op))
        r = tileOp(op, matmul.getLhs(), matmul.getRhs());
      return failed(r) ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

// Options of the whole pipeline: the knobs of the passes inside it.
struct ForgePipelineOptions : PassPipelineOptions<ForgePipelineOptions> {
  Option<int64_t> alignment{*this, "alignment",
                            llvm::cl::desc("Byte alignment of every buffer offset"),
                            llvm::cl::init(64)};
  Option<int64_t> budget{*this, "budget", llvm::cl::desc("Bytes of staged input slices"),
                         llvm::cl::init(planner::TileConfig().budget)};
  Option<int64_t> accBudget{*this, "acc-budget",
                            llvm::cl::desc("Bytes of fp32 accumulator tile"),
                            llvm::cl::init(planner::TileConfig().acc_budget)};
  Option<int64_t> stages{*this, "stages", llvm::cl::desc("Input slices kept in flight"),
                         llvm::cl::init(planner::TileConfig().stages)};
};

// fuse -> tile -> memory plan, on every function. Fusion comes first so tiles and buffers are
// chosen for the fused ops, and planning needs no tiles, so it goes last.
void buildForgePipeline(OpPassManager &pm, const ForgePipelineOptions &options) {
  OpPassManager &fn = pm.nest<func::FuncOp>();
  fn.addPass(std::make_unique<FusePass>());
  auto tile = std::make_unique<TilePass>();
  tile->budget = options.budget;
  tile->accBudget = options.accBudget;
  tile->stages = options.stages;
  fn.addPass(std::move(tile));
  auto plan = std::make_unique<MemoryPlanPass>();
  plan->alignment = options.alignment;
  fn.addPass(std::move(plan));
}

} // namespace

void registerForgePasses() {
  PassPipelineRegistration<ForgePipelineOptions>(
      "forge-pipeline", "Fuse, choose tile sizes, then plan buffer memory", buildForgePipeline);
  PassRegistration<PrintLivenessPass>();
  PassRegistration<MemoryPlanPass>();
  PassRegistration<FusePass>();
  PassRegistration<TilePass>();
}
} // namespace forge
