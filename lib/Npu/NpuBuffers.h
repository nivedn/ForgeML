// The SRAM buffers of a function and how long each is alive: what both --npu-verify-sram and
// --npu-plan-sram need. A buffer is alive from its sram.alloc to its last user, both positions
// counted in the top-level ops of the function body, as the memory planner counts them
// (docs/memory-planner-design.md, D1).
#ifndef NPU_NPUBUFFERS_H
#define NPU_NPUBUFFERS_H

#include "Npu/NpuConfig.h"
#include "Npu/NpuOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace npu {

struct SramBuffer {
  SramAllocOp op;
  int64_t size = 0;          // bytes, rounded up to the alignment
  int64_t def = 0, last = 0; // positions in the function body, both inclusive
  std::optional<int64_t> offset;
};

struct SramBuffers {
  llvm::SmallVector<SramBuffer> buffers; // in program order
  int64_t positions = 0;                 // number of top-level ops
  llvm::SmallVector<mlir::Operation *> ops; // the top-level ops, by position
};

// Fails (after emitting an error) for an sram.alloc that is not directly in the function body.
inline mlir::FailureOr<SramBuffers> collectSramBuffers(mlir::func::FuncOp fn) {
  using namespace mlir;
  SramBuffers out;
  if (fn.getBody().empty())
    return out;
  if (!fn.getBody().hasOneBlock()) {
    bool any = false;
    fn.walk([&](SramAllocOp alloc) {
      alloc.emitError("the function body must be one block");
      any = true;
    });
    if (any)
      return failure();
    return out;
  }
  Block &body = fn.getBody().front();
  llvm::DenseMap<Operation *, int64_t> position;
  for (Operation &op : body) {
    position[&op] = out.positions++;
    out.ops.push_back(&op);
  }

  bool bad = false;
  fn.walk([&](SramAllocOp alloc) {
    if (alloc->getBlock() != &body) {
      alloc.emitError("sram.alloc must be directly in the function body, not in a nested region");
      bad = true;
      return;
    }
    SramBuffer b;
    b.op = alloc;
    auto type = cast<MemRefType>(alloc.getBuffer().getType());
    b.size = alignUp(type.getNumElements() * elementBytes(type.getElementType()));
    b.def = b.last = position[alloc];
    for (Operation *user : alloc.getBuffer().getUsers())
      b.last = std::max(b.last, position[body.findAncestorOpInBlock(*user)]);
    if (alloc.getOffset())
      b.offset = *alloc.getOffset();
    out.buffers.push_back(b);
  });
  if (bad)
    return failure();
  return out;
}

} // namespace npu

#endif // NPU_NPUBUFFERS_H
