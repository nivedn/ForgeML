#include "Forge/ForgeLiveness.h"

#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

namespace forge {

// Bytes of a statically shaped tensor, or failure after an error on `op`.
static FailureOr<int64_t> byteSize(Operation *op, Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape() || !tensor.getElementType().isIntOrFloat())
    return op->emitError("memory planning needs a static ranked tensor result, got ")
           << type;
  int64_t bytes = (tensor.getElementType().getIntOrFloatBitWidth() + 7) / 8;
  return tensor.getNumElements() * bytes;
}

FailureOr<FuncLiveness> analyzeLiveness(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock())
    return fn.emitError("memory planning expects a single-block function");
  Block &body = fn.getBody().front();

  FuncLiveness out;
  auto addValue = [&](Value v, int64_t size, bool external) {
    out.valueIndex[v] = out.graph.values.size();
    out.graph.values.push_back({"v" + std::to_string(out.graph.values.size()), size, external, false});
  };

  for (BlockArgument arg : body.getArguments())
    addValue(arg, 0, /*external=*/true);

  for (Operation &op : body) {
    if (isa<func::ReturnOp>(op)) {
      for (Value v : op.getOperands()) {
        planner::Value &pv = out.graph.values[out.valueIndex[v]];
        if (!pv.external)
          pv.output = true;
      }
      continue;
    }
    if (op.getName().getDialectNamespace() != "forge")
      return op.emitError("memory planning only supports forge ops");
    if (op.getNumResults() != 1)
      return op.emitError("memory planning expects exactly one result");

    if (op.getName().getStringRef() == "forge.const") { // weights stay outside the arena (D2)
      addValue(op.getResult(0), 0, /*external=*/true);
      continue;
    }

    FailureOr<int64_t> size = byteSize(&op, op.getResult(0).getType());
    if (failed(size))
      return failure();
    planner::Op node;
    for (Value operand : op.getOperands())
      node.reads.push_back(out.valueIndex.at(operand));
    node.result = out.graph.values.size();
    addValue(op.getResult(0), *size, /*external=*/false);
    out.graph.ops.push_back(node);
    out.ops.push_back(&op);
  }

  out.intervals = planner::compute_liveness(out.graph);
  return out;
}

} // namespace forge
