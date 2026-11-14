#ifndef FORGE_FORGELIVENESS_H
#define FORGE_FORGELIVENESS_H

#include "memory_planner/liveness.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace forge {

// A function's forge ops as the standalone planner's toy graph, plus the
// liveness of every intermediate value (decisions D1 and D2).
struct FuncLiveness {
  planner::Graph graph;
  // ops[i] is the forge op that runs at time i (the same i as graph.ops[i]).
  llvm::SmallVector<mlir::Operation *> ops;
  // Index into graph.values for every function argument and op result.
  llvm::DenseMap<mlir::Value, int> valueIndex;
  // One interval per planned value, in op order; intervals[i] belongs to ops[i].
  std::vector<planner::Interval> intervals;
};

// Fails, after emitting an error, if the function has more than one block, an
// op outside the forge dialect, or a result that is not a static ranked tensor.
mlir::FailureOr<FuncLiveness> analyzeLiveness(mlir::func::FuncOp fn);

} // namespace forge

#endif // FORGE_FORGELIVENESS_H
