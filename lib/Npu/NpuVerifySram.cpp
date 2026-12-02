// --npu-verify-sram: the checks on a whole function that no single op can make.
//
//  * the buffers alive at once fit in the SRAM, with or without offsets (a lower bound when the
//    offsets are not set yet);
//  * when every buffer has an offset: no two buffers that are alive at once share a byte, and the
//    highest byte used is reported.
//
// A buffer is alive from its sram.alloc to its last user, the way the memory planner defines it.
// The hardware makes two ops that touch the same bytes wait for each other (docs/npu-design.md,
// D2), so an overlap cannot corrupt the timing, it corrupts the data: this is the check for it.

#include "NpuBuffers.h"
#include "log/forge_log.h"
#include "Npu/NpuConfig.h"
#include "Npu/NpuOps.h"
#include "Npu/NpuPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;

namespace npu {
namespace {

struct VerifySramPass : PassWrapper<VerifySramPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifySramPass)

  StringRef getArgument() const final { return "npu-verify-sram"; }
  StringRef getDescription() const final {
    return "Check that the SRAM buffers of a function fit and do not overlap";
  }

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    FailureOr<SramBuffers> found = collectSramBuffers(fn);
    if (failed(found))
      return signalPassFailure();
    SmallVector<SramBuffer> &buffers = found->buffers;
    int64_t next = found->positions;

    // The bytes alive at each position, and the first position that is over the SRAM.
    for (int64_t p = 0; p < next; ++p) {
      int64_t live = 0, count = 0;
      for (const SramBuffer &b : buffers)
        if (b.def <= p && p <= b.last) {
          live += b.size;
          ++count;
        }
      if (live > kSramBytes) {
        FORGE_LOG(Error, "npu-verify-sram") << "@" << fn.getName().str() << " position " << p << ": " << count
                                            << " buffers alive need " << live << " bytes, sram=" << kSramBytes;
        found->ops[p]->emitError("the ") << count << " buffers alive here need " << live
                              << " bytes, and the SRAM has " << kSramBytes;
        return signalPassFailure();
      }
    }

    size_t planned = llvm::count_if(buffers, [](const SramBuffer &b) { return b.offset.has_value(); });
    if (planned == 0 || buffers.empty())
      return;
    for (const SramBuffer &b : buffers)
      if (!b.offset) {
        SramAllocOp op = b.op;
        op.emitError("has no offset, but other buffers of this function have one");
        return signalPassFailure();
      }

    int64_t highWater = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
      highWater = std::max(highWater, *buffers[i].offset + buffers[i].size);
      for (size_t j = 0; j < i; ++j) {
        const SramBuffer &a = buffers[j], &b = buffers[i];
        bool aliveTogether = a.def <= b.last && b.def <= a.last;
        bool shareBytes = *a.offset < *b.offset + b.size && *b.offset < *a.offset + a.size;
        if (aliveTogether && shareBytes) {
          FORGE_LOG(Error, "npu-verify-sram") << "@" << fn.getName().str() << " overlap: [" << *a.offset << ","
                                              << *a.offset + a.size << ") and [" << *b.offset << ","
                                              << *b.offset + b.size << ") are alive together";
          SramAllocOp first = a.op, second = b.op;
          InFlightDiagnostic d = second.emitError("buffer at ")
                                 << *b.offset << " (" << b.size << " bytes) overlaps a buffer that is alive at the same time, at "
                                 << *a.offset << " (" << a.size << " bytes)";
          d.attachNote(first.getLoc()) << "the other buffer";
          return signalPassFailure();
        }
      }
    }
    FORGE_LOG(Info, "npu-verify-sram") << "@" << fn.getName().str() << " buffers=" << buffers.size()
                                       << " high_water=" << highWater << " sram=" << kSramBytes << " ok";
    fn.emitRemark() << "SRAM high-water mark " << highWater << " bytes of " << kSramBytes;
  }
};

} // namespace

void registerNpuPasses() {
  PassRegistration<VerifySramPass>();
  registerNpuPlanPass();
  registerNpuDoubleBufferPass();
  registerConvertForgeToNpuPass();
}

} // namespace npu
