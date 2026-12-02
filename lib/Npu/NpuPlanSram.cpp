// --npu-plan-sram: gives every sram.alloc of a function its offset.
//
// This is the memory planner of docs/memory-planner-design.md, unchanged: the SRAM buffers are
// the values of a graph whose ops are the top-level ops of the function body, a buffer is alive
// from its sram.alloc to its last user, and greedy-by-size places them. All the pass adds is the
// capacity: a plan that needs more than the 3 MiB of the SRAM is an error, and the error says
// whether any plan could have fit.
//
// One consequence worth knowing (docs/npu-design.md, "T69"): the planner reuses an address as
// soon as a buffer is dead, so the *program order* decides how many buffers the program has. A
// load issued after the matmul that read the previous slice gets the previous slice's address
// and waits for it; a load issued before it gets its own.

#include "NpuBuffers.h"
#include "Npu/NpuPasses.h"
#include "memory_planner/check.h"
#include "memory_planner/plan.h"
#include "log/forge_log.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;

namespace npu {
namespace {

struct PlanSramPass : PassWrapper<PlanSramPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanSramPass)

  StringRef getArgument() const final { return "npu-plan-sram"; }
  StringRef getDescription() const final {
    return "Give every sram.alloc an offset with the memory planner, within the 3 MiB of the SRAM";
  }

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    FailureOr<SramBuffers> found = collectSramBuffers(fn);
    if (failed(found))
      return signalPassFailure();
    if (found->buffers.empty())
      return;

    // One graph op per top-level op, so op index = position; only the allocs define a value of
    // a size, the others a zero-size one that the planner skips.
    planner::Graph g;
    for (int64_t p = 0; p < found->positions; ++p) {
      g.values.push_back({"p" + std::to_string(p), 0, /*external=*/true, /*output=*/false});
      g.ops.push_back({static_cast<int>(p), {}});
    }
    for (const SramBuffer &b : found->buffers) {
      g.values[b.def].size = b.size;
      g.values[b.def].external = false;
      if (b.last > b.def)
        g.ops[b.last].reads.push_back(static_cast<int>(b.def));
    }

    planner::Plan plan = planner::plan_greedy(g, kAlign);
    std::string problem = planner::check_plan(g, plan, kAlign);
    if (!problem.empty()) {
      fn.emitError("internal error, invalid SRAM plan: ") << problem;
      return signalPassFailure();
    }

    int64_t lower = planner::lower_bound(g, kAlign);
    int64_t noReuse = planner::total_size(g, kAlign);
    FORGE_LOG(Info, "npu-plan-sram") << "@" << fn.getName().str() << " buffers=" << found->buffers.size()
                                     << " peak=" << plan.peak << " no_reuse=" << noReuse << " lower_bound=" << lower
                                     << " sram=" << kSramBytes;
    if (plan.peak > kSramBytes) {
      FORGE_LOG(Error, "npu-plan-sram") << "@" << fn.getName().str() << " does not fit: peak=" << plan.peak
                                        << " sram=" << kSramBytes << " lower_bound=" << lower
                                        << (lower > kSramBytes ? " (no plan can fit)" : " (a better plan may exist)");
      InFlightDiagnostic d = fn.emitError("the SRAM plan needs ")
                             << plan.peak << " bytes and the SRAM has " << kSramBytes;
      if (lower > kSramBytes)
        d << ": even the best possible plan needs " << lower << " (the most bytes alive at once)";
      else
        d << ": a plan of " << lower << " bytes is not ruled out, but the greedy planner did not find it";
      return signalPassFailure();
    }

    Builder b(fn.getContext());
    for (const SramBuffer &buf : found->buffers) {
      SramAllocOp op = buf.op;
      op.setOffsetAttr(b.getI64IntegerAttr(plan.offset[buf.def]));
    }
    fn->setAttr("npu.sram_peak", b.getI64IntegerAttr(plan.peak));
    fn.emitRemark() << "SRAM plan " << plan.peak << " bytes (no reuse " << noReuse
                    << ", lower bound " << lower << ", SRAM " << kSramBytes << ")";
  }
};

} // namespace

void registerNpuPlanPass() { PassRegistration<PlanSramPass>(); }

} // namespace npu
