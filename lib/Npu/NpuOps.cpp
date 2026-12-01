#include "Npu/NpuOps.h"

#include "Npu/NpuConfig.h"
#include "mlir/IR/Matchers.h"

#include <cmath>
#include <string>
#include <vector>

using namespace mlir;
using namespace npu;

#include "Npu/NpuOpsEnums.cpp.inc"

#define GET_OP_CLASSES
#include "Npu/NpuOps.cpp.inc"

namespace {

bool inSram(MemRefType t) {
  auto space = dyn_cast_or_null<IntegerAttr>(t.getMemorySpace());
  return space && space.getInt() == kSramSpace;
}

bool inDdr(MemRefType t) {
  Attribute space = t.getMemorySpace();
  return !space || (isa<IntegerAttr>(space) && cast<IntegerAttr>(space).getInt() == 0);
}

enum Kind : unsigned { F32 = 1, I8 = 2, I32 = 4, AnyKind = 7 };

std::string kindNames(unsigned kinds) {
  std::vector<std::string> names;
  for (auto [bit, name] : {std::pair<unsigned, const char *>{F32, "f32"}, {I8, "i8"}, {I32, "i32"}})
    if (kinds & bit)
      names.push_back(name);
  std::string out;
  for (size_t i = 0; i < names.size(); ++i)
    out += (i == 0 ? "" : i + 1 == names.size() ? " or " : ", ") + names[i];
  return out;
}

bool hasKind(Type t, unsigned kinds) {
  return ((kinds & F32) && t.isF32()) || ((kinds & I8) && t.isInteger(8)) ||
         ((kinds & I32) && t.isInteger(32));
}

// What every memref has to be: static, row-major, of the given rank(s) and of an element type in
// `kinds` (f32 only, unless the op takes the int8 types of T81).
LogicalResult checkShape(Operation *op, StringRef what, Type type, MemRefType &out, int64_t rankLo,
                         int64_t rankHi, unsigned kinds = F32) {
  out = dyn_cast<MemRefType>(type);
  if (!out)
    return op->emitOpError(what) << " must be a memref, got " << type;
  if (out.getRank() < rankLo || out.getRank() > rankHi)
    return op->emitOpError(what) << " must have rank " << rankLo
                                 << (rankLo == rankHi ? "" : " or " + std::to_string(rankHi))
                                 << ", got " << out;
  if (!out.hasStaticShape())
    return op->emitOpError(what) << " must have a static shape, got " << out;
  if (!hasKind(out.getElementType(), kinds))
    return op->emitOpError(what) << (kinds == F32 ? " must hold f32 (the only type of v1), got "
                                                  : " must hold " + kindNames(kinds) + ", got ")
                                 << out;
  if (!out.getLayout().isIdentity())
    return op->emitOpError(what) << " must be row-major with no layout map, got " << out;
  return success();
}

LogicalResult checkSramBuffer(Operation *op, StringRef what, Type type, MemRefType &out,
                              int64_t rankLo = 2, int64_t rankHi = 2, unsigned kinds = F32) {
  if (failed(checkShape(op, what, type, out, rankLo, rankHi, kinds)))
    return failure();
  if (!inSram(out))
    return op->emitOpError(what) << " must be in the SRAM (memory space " << kSramSpace
                                 << "), got " << out;
  return success();
}

LogicalResult checkDdrMatrix(Operation *op, StringRef what, Type type, MemRefType &out,
                             unsigned kinds = F32) {
  if (failed(checkShape(op, what, type, out, 2, 2, kinds)))
    return failure();
  if (!inDdr(out))
    return op->emitOpError(what) << " must be in DDR (memory space 0), got " << out;
  return success();
}

// The window [at, at + extent) of a dimension of `size`, when `at` is a known constant.
LogicalResult checkWindow(Operation *op, Value at, int64_t extent, int64_t size, StringRef axis,
                          MemRefType ddr) {
  APInt value;
  if (!matchPattern(at, m_ConstantInt(&value)))
    return success(); // not known here: the simulator checks it when it runs
  int64_t start = value.getSExtValue();
  if (start < 0 || start + extent > size)
    return op->emitOpError("window of ")
           << extent << " " << axis << " starting at " << start << " is outside " << ddr;
  return success();
}

LogicalResult checkDma(Operation *op, Value row, Value col, MemRefType ddr, MemRefType sram) {
  if (failed(checkWindow(op, row, sram.getDimSize(0), ddr.getDimSize(0), "rows", ddr)) ||
      failed(checkWindow(op, col, sram.getDimSize(1), ddr.getDimSize(1), "columns", ddr)))
    return failure();
  return success();
}

} // namespace

LogicalResult SramAllocOp::verify() {
  MemRefType type;
  if (failed(checkSramBuffer(*this, "result", getBuffer().getType(), type, 1, 2, AnyKind)))
    return failure();
  if (!getOffset())
    return success();
  int64_t offset = *getOffset();
  int64_t size = alignUp(type.getNumElements() * elementBytes(type.getElementType()));
  if (offset < 0 || offset % kAlign != 0)
    return emitOpError("offset ") << offset << " must be a non-negative multiple of " << kAlign;
  if (offset + size > kSramBytes)
    return emitOpError("buffer at ") << offset << " of " << size << " bytes ends at "
                                     << offset + size << ", past the " << kSramBytes
                                     << " bytes of the SRAM";
  return success();
}

LogicalResult DmaLoadOp::verify() {
  MemRefType ddr, sram;
  if (failed(checkDdrMatrix(*this, "source", getSource().getType(), ddr, AnyKind)) ||
      failed(checkSramBuffer(*this, "destination", getDestination().getType(), sram, 2, 2,
                             AnyKind)))
    return failure();
  if (ddr.getElementType() != sram.getElementType())
    return emitOpError("source and destination must hold the same type, got ") << ddr << " and " << sram;
  return checkDma(*this, getRow(), getCol(), ddr, sram);
}

LogicalResult DmaStoreOp::verify() {
  MemRefType ddr, sram;
  if (failed(checkSramBuffer(*this, "source", getSource().getType(), sram, 2, 2, AnyKind)) ||
      failed(checkDdrMatrix(*this, "destination", getDestination().getType(), ddr, AnyKind)))
    return failure();
  if (ddr.getElementType() != sram.getElementType())
    return emitOpError("source and destination must hold the same type, got ") << sram << " and " << ddr;
  return checkDma(*this, getRow(), getCol(), ddr, sram);
}

LogicalResult MatmulTileOp::verify() {
  MemRefType lhs, rhs, out;
  if (failed(checkSramBuffer(*this, "lhs", getLhs().getType(), lhs, 2, 2, F32 | I8)) ||
      failed(checkSramBuffer(*this, "rhs", getRhs().getType(), rhs, 2, 2, F32 | I8)) ||
      failed(checkSramBuffer(*this, "output", getOutput().getType(), out, 2, 2, F32 | I32)))
    return failure();
  // f32 x f32 into f32, or i8 x i8 into an i32 accumulator
  bool ints = lhs.getElementType().isInteger(8);
  if (rhs.getElementType() != lhs.getElementType() ||
      out.getElementType().isInteger(32) != ints)
    return emitOpError("operands must be f32 with an f32 output, or i8 with an i32 output, got ")
           << lhs << ", " << rhs << " and " << out;
  int64_t m = lhs.getDimSize(0), k = lhs.getDimSize(1), n = rhs.getDimSize(1);
  if (rhs.getDimSize(0) != k)
    return emitOpError("inner dimensions do not agree: lhs is ") << lhs << " and rhs is " << rhs;
  if (out.getDimSize(0) != m || out.getDimSize(1) != n)
    return emitOpError("output must be [") << m << ", " << n << "] for [" << m << ", " << k
                                           << "] x [" << k << ", " << n << "], got " << out;
  if (getOutput() == getLhs() || getOutput() == getRhs())
    return emitOpError("output must be a different buffer from lhs and rhs");
  return success();
}

namespace {
// `attr` must hold `count` values, each at least `lo`.
LogicalResult checkPair(Operation *op, StringRef name, ArrayRef<int64_t> v, size_t count,
                        int64_t lo) {
  if (v.size() != count)
    return op->emitOpError(name) << " must have " << count << " values, got " << v.size();
  for (int64_t x : v)
    if (x < lo)
      return op->emitOpError(name) << " values must be at least " << lo << ", got " << x;
  return success();
}
} // namespace

LogicalResult HostIm2ColOp::verify() {
  MemRefType src, dst;
  if (failed(checkDdrMatrix(*this, "source", getSource().getType(), src)) ||
      failed(checkDdrMatrix(*this, "result", getResult().getType(), dst)) ||
      failed(checkPair(*this, "image", getImage(), 3, 1)) ||
      failed(checkPair(*this, "kernel", getKernel(), 2, 1)) ||
      failed(checkPair(*this, "strides", getStrides(), 2, 1)) ||
      failed(checkPair(*this, "padding", getPadding(), 2, 0)))
    return failure();
  int64_t c = getImage()[0], h = getImage()[1], w = getImage()[2];
  StringRef layout = getLayout();
  int64_t wantRows, wantCols;
  if (layout == "nchw")
    wantRows = c * h, wantCols = w;
  else if (layout == "pixels")
    wantRows = h * w, wantCols = c;
  else
    return emitOpError("layout must be \"nchw\" or \"pixels\", got \"") << layout << "\"";
  if (src.getDimSize(0) != wantRows || src.getDimSize(1) != wantCols)
    return emitOpError("the source of a ")
           << layout << " image [" << c << ", " << h << ", " << w << "] must be [" << wantRows
           << ", " << wantCols << "], got " << src;
  int64_t kh = getKernel()[0], kw = getKernel()[1], sh = getStrides()[0], sw = getStrides()[1];
  int64_t ph = getPadding()[0], pw = getPadding()[1];
  if (h + 2 * ph < kh || w + 2 * pw < kw)
    return emitOpError("the kernel [") << kh << ", " << kw << "] does not fit the padded image";
  int64_t oh = (h + 2 * ph - kh) / sh + 1, ow = (w + 2 * pw - kw) / sw + 1;
  if (dst.getDimSize(0) != oh * ow || dst.getDimSize(1) != c * kh * kw)
    return emitOpError("the result must be [") << oh * ow << ", " << c * kh * kw << "], got " << dst;
  return success();
}

LogicalResult HostToNchwOp::verify() {
  MemRefType src, dst;
  if (failed(checkDdrMatrix(*this, "source", getSource().getType(), src)) ||
      failed(checkDdrMatrix(*this, "result", getResult().getType(), dst)) ||
      failed(checkPair(*this, "image", getImage(), 3, 1)))
    return failure();
  int64_t c = getImage()[0], h = getImage()[1], w = getImage()[2];
  if (src.getDimSize(0) != h * w || src.getDimSize(1) != c)
    return emitOpError("the source of an image [") << c << ", " << h << ", " << w << "] must be ["
                                                   << h * w << ", " << c << "], got " << src;
  if (dst.getDimSize(0) != c * h || dst.getDimSize(1) != w)
    return emitOpError("the result must be [") << c * h << ", " << w << "], got " << dst;
  return success();
}

LogicalResult DequantizeOp::verify() {
  MemRefType in, scale, out;
  if (failed(checkSramBuffer(*this, "input", getInput().getType(), in, 2, 2, I32)) ||
      failed(checkSramBuffer(*this, "scale", getScale().getType(), scale, 1, 2, F32)) ||
      failed(checkSramBuffer(*this, "output", getOutput().getType(), out, 2, 2, F32)))
    return failure();
  if (scale.getRank() == 2 && scale.getDimSize(0) != 1)
    return emitOpError("scale must be a vector or a single row, got ") << scale;
  if (scale.getNumElements() != in.getDimSize(1))
    return emitOpError("there are ") << scale.getNumElements() << " scales but the input has "
                                     << in.getDimSize(1) << " columns";
  if (out.getShape() != in.getShape())
    return emitOpError("output must be [") << in.getDimSize(0) << ", " << in.getDimSize(1)
                                           << "] like the input, got " << out;
  if (getOutput() == getInput())
    return emitOpError("output must be a different buffer from the input");
  return success();
}

LogicalResult QuantizeOp::verify() {
  MemRefType in, out;
  if (failed(checkSramBuffer(*this, "input", getInput().getType(), in, 2, 2, F32)) ||
      failed(checkSramBuffer(*this, "output", getOutput().getType(), out, 2, 2, I8)))
    return failure();
  float scale = getScale().convertToFloat();
  if (!(scale > 0) || !std::isfinite(scale))
    return emitOpError("the scale must be a finite number greater than zero, got ") << scale;
  if (out.getShape() != in.getShape())
    return emitOpError("output must be [") << in.getDimSize(0) << ", " << in.getDimSize(1)
                                           << "] like the input, got " << out;
  return success();
}

LogicalResult EltwiseOp::verify() {
  MemRefType buffer;
  if (failed(checkSramBuffer(*this, "buffer", getBuffer().getType(), buffer)))
    return failure();
  if (getKind() == EltwiseKind::Relu) {
    if (getOperand())
      return emitOpError("relu takes no operand");
    return success();
  }
  if (!getOperand())
    return emitOpError("bias_add needs the bias vector as its operand");
  MemRefType bias;
  if (failed(checkSramBuffer(*this, "operand", getOperand().getType(), bias, 1, 2)))
    return failure();
  if (bias.getRank() == 2 && bias.getDimSize(0) != 1)
    return emitOpError("operand must be a vector or a single row, got ") << bias;
  if (bias.getNumElements() != buffer.getDimSize(1))
    return emitOpError("the bias has ")
           << bias.getNumElements() << " values but the buffer has " << buffer.getDimSize(1)
           << " columns";
  return success();
}
