// --npu-double-buffer: issue the loads of the next step before the matmul of this one.
//
// The program the lowering writes loads the slices of a K step *after* the matmul of the step
// before. Planned as it is, those slices are born where the previous ones died: one buffer, and
// the load waits for the matmul (docs/npu-design.md, "T69: what was built"). This pass moves the
// loads (and the sram.alloc of what they load into) to just before the matmul that precedes the
// op that uses them, so the two steps' slices are alive together and the planner gives them
// different addresses. The accumulator of the next output tile moves with them, so that tile
// computes while the previous one is still being stored.
//
// Only ops that cannot change a result move: an sram.alloc has no effect, and a load into a
// buffer nothing has touched yet writes only that buffer. What it must not cross is a store to
// DDR bytes the load reads (a layer reads what the layer before it wrote), checked on the
// windows, and a host op (T79) that writes the matrix it reads. Distinct DDR memrefs are taken not to alias. The depth is one matmul, that is two
// buffers, the `stages = 2` of the tile pass; more would need more SRAM than D5 reserves.
//
// It runs before --npu-plan-sram (a program with offsets is refused) and is idempotent: where a
// load goes is decided by the op that uses it, not by where the load is.

#include "Npu/NpuConfig.h"
#include "Npu/NpuOps.h"
#include "Npu/NpuPasses.h"
#include "log/forge_log.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;

namespace npu {
namespace {

std::optional<int64_t> constant(Value v) {
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto i = dyn_cast<IntegerAttr>(c.getValue()))
      return i.getInt();
  return std::nullopt;
}

// The bytes of a DDR matrix a DMA touches: a window of the shape of its SRAM buffer.
struct Window {
  Value matrix;
  std::optional<int64_t> row, col; // none: not a constant, so the whole matrix
  int64_t rows, cols;
};

Window windowOf(Value matrix, Value row, Value col, Value buffer) {
  auto shape = cast<MemRefType>(buffer.getType());
  return {matrix, constant(row), constant(col), shape.getDimSize(0), shape.getDimSize(1)};
}

bool overlap(const Window &a, const Window &b) {
  if (a.matrix != b.matrix)
    return false;
  if (!a.row || !a.col || !b.row || !b.col)
    return true;
  return *a.row < *b.row + b.rows && *b.row < *a.row + a.rows && *a.col < *b.col + b.cols &&
         *b.col < *a.col + a.cols;
}

struct DoubleBufferPass : PassWrapper<DoubleBufferPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DoubleBufferPass)

  StringRef getArgument() const final { return "npu-double-buffer"; }
  StringRef getDescription() const final {
    return "Issue the loads (and the accumulator) of the next step before the matmul of this one";
  }

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    if (fn.getBody().empty())
      return;
    if (!fn.getBody().hasOneBlock()) {
      fn.emitError("the function body must be one block");
      return signalPassFailure();
    }
    Block &body = fn.getBody().front();

    // Ops that only define a value (constants, DDR buffers, globals) are not scheduled. All the
    // others are moved to the end of the body in their new order, which leaves the definitions
    // above them, so a load never ends up above the definition of what it reads.
    SmallVector<Operation *> prog;
    for (Operation &op : body.without_terminator()) {
      if (isa<arith::ConstantOp, memref::GetGlobalOp, memref::AllocOp>(op)) {
        continue;
      } else if (auto alloc = dyn_cast<SramAllocOp>(op)) {
        if (alloc.getOffset()) {
          alloc.emitError("already has an offset: run --npu-double-buffer before --npu-plan-sram");
          return signalPassFailure();
        }
        prog.push_back(&op);
      } else if (isa<DmaLoadOp, DmaStoreOp, MatmulTileOp, EltwiseOp, DequantizeOp, QuantizeOp,
                     HostIm2ColOp, HostToNchwOp>(op)) {
        prog.push_back(&op);
      } else {
        op.emitError("--npu-double-buffer does not know how to order ") << op.getName();
        return signalPassFailure();
      }
    }

    int64_t n = prog.size();
    DenseMap<Operation *, int64_t> pos;
    for (int64_t i = 0; i < n; ++i)
      pos[prog[i]] = i;
    // prevMm[i]: the last matmul strictly before op i, or -1.
    SmallVector<int64_t> prevMm(n, -1);
    for (int64_t i = 1; i < n; ++i)
      prevMm[i] = isa<MatmulTileOp>(prog[i - 1]) ? i - 1 : prevMm[i - 1];

    // The users of a buffer by position, first one first.
    auto usersOf = [&](Value v) {
      SmallVector<int64_t> p;
      for (Operation *u : v.getUsers())
        p.push_back(pos.at(u));
      llvm::sort(p);
      return p;
    };

    // target[i]: the matmul op i moves in front of, or -1 when it stays.
    SmallVector<int64_t> target(n, -1);
    for (int64_t i = 0; i < n; ++i) {
      auto load = dyn_cast<DmaLoadOp>(prog[i]);
      if (!load)
        continue;
      Value dst = load.getDestination();
      if (!dst.getDefiningOp<SramAllocOp>())
        continue;
      SmallVector<int64_t> users = usersOf(dst);
      // Movable only if it is the first and only load of a buffer that something then uses.
      if (users.size() < 2 || users[0] != i || isa<DmaLoadOp>(prog[users[1]]))
        continue;
      int64_t t = prevMm[users[1]];
      if (t < 0 || t > i)
        continue;
      Window mine = windowOf(load.getSource(), load.getRow(), load.getCol(), dst);
      bool blocked = false;
      for (int64_t j = t + 1; j < i && !blocked; ++j) {
        if (auto store = dyn_cast<DmaStoreOp>(prog[j]))
          blocked = overlap(mine, windowOf(store.getDestination(), store.getRow(), store.getCol(),
                                           store.getSource()));
        // A host op writes the whole of its result matrix.
        else if (auto im = dyn_cast<HostIm2ColOp>(prog[j]))
          blocked = im.getResult() == load.getSource();
        else if (auto nchw = dyn_cast<HostToNchwOp>(prog[j]))
          blocked = nchw.getResult() == load.getSource();
      }
      if (!blocked && t < i)
        target[i] = t;
    }
    for (int64_t i = 0; i < n; ++i) {
      auto alloc = dyn_cast<SramAllocOp>(prog[i]);
      if (!alloc)
        continue;
      SmallVector<int64_t> users = usersOf(alloc.getBuffer());
      if (users.empty())
        continue;
      int64_t first = users[0];
      if (isa<DmaLoadOp>(prog[first])) {
        // goes where its load goes, if that moves and the alloc is below the new place
        int64_t t = target[first];
        target[i] = (t >= 0 && t < i) ? t : -1;
      } else {
        int64_t t = prevMm[first];
        target[i] = (t >= 0 && t < i) ? t : -1;
      }
    }

    // The new order: each mover just before its matmul, in the order they had.
    SmallVector<SmallVector<int64_t>> before(n);
    for (int64_t i = 0; i < n; ++i)
      if (target[i] >= 0)
        before[target[i]].push_back(i);
    SmallVector<Operation *> order;
    for (int64_t i = 0; i < n; ++i) {
      if (target[i] >= 0)
        continue;
      for (int64_t m : before[i])
        order.push_back(prog[m]);
      order.push_back(prog[i]);
    }
    Operation *terminator = body.getTerminator();
    for (Operation *op : order)
      op->moveBefore(terminator);
    int64_t moved = llvm::count_if(target, [](int64_t t) { return t >= 0; });
    FORGE_LOG(Info, "npu-double-buffer") << "@" << fn.getName().str() << " ops=" << n << " moved_ahead=" << moved
                                         << " (loads and buffers issued before the previous matmul)";
  }
};

} // namespace

void registerNpuDoubleBufferPass() { PassRegistration<DoubleBufferPass>(); }

} // namespace npu
