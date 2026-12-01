#include "Forge/ForgeOps.h"

#include <cmath>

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

namespace {
// The scales of a quantize or dequantize against the shape of the tensor they apply to.
LogicalResult checkScales(Operation *op, ArrayAttr scales, std::optional<int64_t> axis,
                          RankedTensorType tensor) {
  if (scales.empty())
    return op->emitOpError("needs at least one scale");
  for (Attribute a : scales) {
    float s = cast<FloatAttr>(a).getValue().convertToFloat();
    if (!(s > 0) || !std::isfinite(s))
      return op->emitOpError("every scale must be a finite number greater than zero, got ") << s;
  }
  if (scales.size() == 1) {
    if (axis)
      return op->emitOpError("a single scale quantizes the whole tensor: remove the axis");
    return success();
  }
  if (!axis)
    return op->emitOpError("per-channel scales need an axis");
  if (*axis < 0 || *axis >= tensor.getRank())
    return op->emitOpError("axis ") << *axis << " is out of range for rank " << tensor.getRank();
  if (static_cast<int64_t>(scales.size()) != tensor.getDimSize(*axis))
    return op->emitOpError("has ") << scales.size() << " scales but dimension " << *axis
                                   << " has " << tensor.getDimSize(*axis) << " elements";
  return success();
}

LogicalResult checkSameShape(Operation *op, RankedTensorType in, RankedTensorType out) {
  if (in.getShape() != out.getShape())
    return op->emitOpError("result shape must equal the operand shape, got ") << out;
  return success();
}
} // namespace

LogicalResult QuantizeOp::verify() {
  auto in = dyn_cast<RankedTensorType>(getInput().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!in || !out)
    return emitOpError("expects ranked tensor types");
  if (!in.getElementType().isF32())
    return emitOpError("expects an f32 operand, got ") << in;
  if (!out.getElementType().isInteger(8))
    return emitOpError("expects an i8 result, got ") << out;
  if (failed(checkSameShape(*this, in, out)))
    return failure();
  return checkScales(*this, getScale(), getAxis(), in);
}

LogicalResult DequantizeOp::verify() {
  auto in = dyn_cast<RankedTensorType>(getInput().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!in || !out)
    return emitOpError("expects ranked tensor types");
  if (!in.getElementType().isInteger(8) && !in.getElementType().isInteger(32))
    return emitOpError("expects an i8 or i32 operand, got ") << in;
  if (!out.getElementType().isF32())
    return emitOpError("expects an f32 result, got ") << out;
  if (failed(checkSameShape(*this, in, out)))
    return failure();
  return checkScales(*this, getScale(), getAxis(), in);
}

LogicalResult QMatmulOp::verify() {
  auto lhs = dyn_cast<RankedTensorType>(getLhs().getType());
  auto rhs = dyn_cast<RankedTensorType>(getRhs().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!lhs || !rhs || !out)
    return emitOpError("expects ranked tensor types");
  if (lhs.getRank() < 2 || rhs.getRank() != 2)
    return emitOpError("expects lhs of rank >= 2 and rhs of rank 2");
  if (!lhs.getElementType().isInteger(8) || !rhs.getElementType().isInteger(8))
    return emitOpError("expects i8 operands, got ") << lhs << " and " << rhs;
  if (!out.getElementType().isInteger(32))
    return emitOpError("expects an i32 result, got ") << out;
  if (lhs.getShape().back() != rhs.getDimSize(0))
    return emitOpError("inner dimensions do not agree: lhs has ")
           << lhs.getShape().back() << ", rhs has " << rhs.getDimSize(0);
  constexpr int64_t kMaxInner = 2147483647 / (127 * 127);
  if (rhs.getDimSize(0) > kMaxInner)
    return emitOpError("an inner dimension of ")
           << rhs.getDimSize(0) << " could overflow the i32 accumulator (the limit is " << kMaxInner
           << ")";
  SmallVector<int64_t> expected(lhs.getShape());
  expected.back() = rhs.getDimSize(1);
  if (out.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("result shape does not match lhs[..., M, K] x rhs[K, N]");
  return success();
}

LogicalResult Conv2DOp::verify() {
  auto in = dyn_cast<RankedTensorType>(getInput().getType());
  auto weight = dyn_cast<RankedTensorType>(getWeight().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!in || !weight || !out)
    return emitOpError("expects ranked tensor types");
  if (!in.hasStaticShape() || !weight.hasStaticShape() || !out.hasStaticShape())
    return emitOpError("expects static shapes");
  if (in.getRank() != 4 || weight.getRank() != 4)
    return emitOpError("expects a rank-4 input (NCHW) and weight (OIHW)");
  if (in.getElementType() != weight.getElementType() ||
      in.getElementType() != out.getElementType())
    return emitOpError("element types of input, weight and result must match");

  ArrayRef<int64_t> strides = getStrides(), padding = getPadding();
  if (strides.size() != 2 || padding.size() != 2)
    return emitOpError("strides and padding must have two elements each");
  if (strides[0] < 1 || strides[1] < 1)
    return emitOpError("strides must be at least 1");
  if (padding[0] < 0 || padding[1] < 0)
    return emitOpError("padding must not be negative");

  if (in.getDimSize(1) != weight.getDimSize(1))
    return emitOpError("channel counts do not agree: input has ")
           << in.getDimSize(1) << ", weight has " << weight.getDimSize(1);
  if (Value bias = getBias()) {
    auto b = dyn_cast<RankedTensorType>(bias.getType());
    if (!b || b.getRank() != 1 || b.getDimSize(0) != weight.getDimSize(0))
      return emitOpError("expects a bias vector with one element per output channel (")
             << weight.getDimSize(0) << ")";
    if (b.getElementType() != in.getElementType())
      return emitOpError("element types of input, weight and result must match");
  }

  SmallVector<int64_t, 4> expected = {in.getDimSize(0), weight.getDimSize(0), 0, 0};
  for (int axis = 0; axis < 2; ++axis) {
    int64_t padded = in.getDimSize(2 + axis) + 2 * padding[axis];
    int64_t kernel = weight.getDimSize(2 + axis);
    if (padded < kernel)
      return emitOpError("the kernel does not fit the padded input: ")
             << kernel << " > " << padded;
    expected[2 + axis] = (padded - kernel) / strides[axis] + 1;
  }
  if (out.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("result shape does not match the convolution of the input: expected ")
           << expected[0] << "x" << expected[1] << "x" << expected[2] << "x" << expected[3];
  return success();
}

LogicalResult ReshapeOp::verify() {
  auto in = dyn_cast<RankedTensorType>(getInput().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!in || !out)
    return emitOpError("expects ranked tensor types");
  if (!in.hasStaticShape() || !out.hasStaticShape())
    return emitOpError("expects static shapes");
  if (in.getElementType() != out.getElementType())
    return emitOpError("element types of operand and result must match");
  if (in.getNumElements() != out.getNumElements())
    return emitOpError("element counts differ: operand has ")
           << in.getNumElements() << ", result has " << out.getNumElements();
  return success();
}

LogicalResult Im2ColOp::verify() {
  auto in = dyn_cast<RankedTensorType>(getInput().getType());
  auto out = dyn_cast<RankedTensorType>(getResult().getType());
  if (!in || !out)
    return emitOpError("expects ranked tensor types");
  if (!in.hasStaticShape() || !out.hasStaticShape())
    return emitOpError("expects static shapes");
  if (in.getRank() != 4 || out.getRank() != 2)
    return emitOpError("expects a rank-4 input (NCHW) and a rank-2 result");
  if (in.getElementType() != out.getElementType())
    return emitOpError("element types of operand and result must match");

  ArrayRef<int64_t> kernel = getKernel(), strides = getStrides(), padding = getPadding();
  if (kernel.size() != 2 || strides.size() != 2 || padding.size() != 2)
    return emitOpError("kernel, strides and padding must have two elements each");
  if (kernel[0] < 1 || kernel[1] < 1)
    return emitOpError("kernel must be at least 1");
  if (strides[0] < 1 || strides[1] < 1)
    return emitOpError("strides must be at least 1");
  if (padding[0] < 0 || padding[1] < 0)
    return emitOpError("padding must not be negative");

  int64_t positions = in.getDimSize(0);
  for (int axis = 0; axis < 2; ++axis) {
    int64_t padded = in.getDimSize(2 + axis) + 2 * padding[axis];
    if (padded < kernel[axis])
      return emitOpError("the kernel does not fit the padded input: ")
             << kernel[axis] << " > " << padded;
    positions *= (padded - kernel[axis]) / strides[axis] + 1;
  }
  int64_t columns = in.getDimSize(1) * kernel[0] * kernel[1];
  if (out.getDimSize(0) != positions || out.getDimSize(1) != columns)
    return emitOpError("result shape does not match the windows of the input: expected ")
           << positions << "x" << columns;
  return success();
}

#define GET_OP_CLASSES
#include "Forge/ForgeOps.cpp.inc"
