#include "Forge/ForgeOps.h"

using namespace mlir;
using namespace forge;

LogicalResult TransposeOp::verify() {
  auto in = dyn_cast<RankedTensorType>(getInput().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!in || !out)
    return emitOpError("expects ranked tensor types");
  if (in.getRank() != 2)
    return emitOpError("expects a rank-2 operand, got rank ") << in.getRank();
  if (in.getElementType() != out.getElementType())
    return emitOpError("element types of operand and result must match");
  if (out.getShape() != ArrayRef<int64_t>{in.getDimSize(1), in.getDimSize(0)})
    return emitOpError("result shape must be the operand shape reversed");
  return success();
}

LogicalResult MatmulOp::verify() {
  auto lhs = dyn_cast<RankedTensorType>(getLhs().getType());
  auto rhs = dyn_cast<RankedTensorType>(getRhs().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!lhs || !rhs || !out)
    return emitOpError("expects ranked tensor types");
  if (lhs.getRank() < 2 || rhs.getRank() != 2)
    return emitOpError("expects lhs of rank >= 2 and rhs of rank 2");
  if (lhs.getElementType() != rhs.getElementType() ||
      lhs.getElementType() != out.getElementType())
    return emitOpError("element types of lhs, rhs and result must match");
  if (lhs.getShape().back() != rhs.getDimSize(0))
    return emitOpError("inner dimensions do not agree: lhs has ")
           << lhs.getShape().back() << ", rhs has " << rhs.getDimSize(0);
  SmallVector<int64_t> expected(lhs.getShape());
  expected.back() = rhs.getDimSize(1);
  if (out.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("result shape does not match lhs[..., M, K] x rhs[K, N]");
  return success();
}

LogicalResult LinearOp::verify() {
  auto in = dyn_cast<RankedTensorType>(getInput().getType());
  auto weight = dyn_cast<RankedTensorType>(getWeight().getType());
  auto bias = dyn_cast<RankedTensorType>(getBias().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!in || !weight || !bias || !out)
    return emitOpError("expects ranked tensor types");
  if (in.getRank() < 2 || weight.getRank() != 2)
    return emitOpError("expects input of rank >= 2 and weight of rank 2");
  if (bias.getRank() != 1)
    return emitOpError("expects a rank-1 bias, got rank ") << bias.getRank();
  Type elem = in.getElementType();
  if (weight.getElementType() != elem || bias.getElementType() != elem ||
      out.getElementType() != elem)
    return emitOpError("element types of input, weight, bias and result must match");
  if (in.getShape().back() != weight.getDimSize(0))
    return emitOpError("inner dimensions do not agree: input has ")
           << in.getShape().back() << ", weight has " << weight.getDimSize(0);
  if (bias.getDimSize(0) != weight.getDimSize(1))
    return emitOpError("bias length does not match the weight's output size: bias has ")
           << bias.getDimSize(0) << ", weight has " << weight.getDimSize(1);
  SmallVector<int64_t> expected(in.getShape());
  expected.back() = weight.getDimSize(1);
  if (out.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("result shape does not match input[..., M, K] x weight[K, N]");
  return success();
}

#define GET_OP_CLASSES
#include "Forge/ForgeOps.cpp.inc"
