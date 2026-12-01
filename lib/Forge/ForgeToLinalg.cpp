// Lowers the forge dialect to linalg, tensor and arith, with dialect conversion. Everything stays
// on tensors; turning them into buffers is bufferization's job. See docs/lowering-design.md.

#include "Forge/ForgeOps.h"
#include "Forge/ForgePasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace forge;

namespace {

RankedTensorType typeOf(Value v) { return cast<RankedTensorType>(v.getType()); }

Value emptyLike(OpBuilder &b, Location loc, RankedTensorType type) {
  return tensor::EmptyOp::create(b, loc, type.getShape(), type.getElementType());
}

Value zeros(OpBuilder &b, Location loc, RankedTensorType type) {
  Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type.getElementType()));
  return linalg::FillOp::create(b, loc, ValueRange{zero}, ValueRange{emptyLike(b, loc, type)})
      .getResult(0);
}

// `bias` copied along the dimensions that are not in `keep`: the bias of a matmul is added to
// every row, and the bias of a convolution to every pixel of its channel.
Value broadcastBias(OpBuilder &b, Location loc, Value bias, RankedTensorType type,
                    ArrayRef<int64_t> added) {
  return linalg::BroadcastOp::create(b, loc, bias, emptyLike(b, loc, type), added)->getResult(0);
}

// The same elements in another shape.
Value reshapeTo(OpBuilder &b, Location loc, Value v, RankedTensorType type) {
  if (typeOf(v) == type)
    return v;
  auto shapeType = RankedTensorType::get({type.getRank()}, b.getI64Type());
  Value shape =
      arith::ConstantOp::create(b, loc, DenseIntElementsAttr::get(shapeType, type.getShape()));
  return tensor::ReshapeOp::create(b, loc, type, v, shape);
}

// The tile chosen by --forge-tile goes with the compute op it was chosen for.
void carryTile(Operation *from, Operation *to) {
  for (StringRef name : {"forge.tile", "forge.tile_bytes"})
    if (Attribute attr = from->getDiscardableAttr(name))
      to->setDiscardableAttr(name, attr);
}

// The indexing map of an operand broadcast against a result: dimensions line up from the right,
// and a dimension of size 1 that meets a bigger one always reads index 0.
AffineMap broadcastMap(RankedTensorType operand, RankedTensorType result) {
  MLIRContext *ctx = operand.getContext();
  int64_t offset = result.getRank() - operand.getRank();
  SmallVector<AffineExpr> exprs;
  for (int64_t i = 0; i < operand.getRank(); ++i)
    exprs.push_back(operand.getDimSize(i) == 1 && result.getDimSize(offset + i) != 1
                        ? getAffineConstantExpr(0, ctx)
                        : getAffineDimExpr(offset + i, ctx));
  return AffineMap::get(result.getRank(), 0, exprs, ctx);
}

// max(x, 0) on every element. Like PyTorch's relu, a NaN stays a NaN.
Value relu(OpBuilder &b, Location loc, Value x) {
  RankedTensorType type = typeOf(x);
  AffineMap id = b.getMultiDimIdentityMap(type.getRank());
  SmallVector<utils::IteratorType> iterators(type.getRank(), utils::IteratorType::parallel);
  return linalg::GenericOp::create(
             b, loc, TypeRange{type}, ValueRange{x}, ValueRange{emptyLike(b, loc, type)},
             ArrayRef<AffineMap>{id, id}, iterators,
             [&](OpBuilder &nested, Location l, ValueRange args) {
               Value zero =
                   arith::ConstantOp::create(nested, l, nested.getZeroAttr(type.getElementType()));
               linalg::YieldOp::create(nested, l,
                                       arith::MaximumFOp::create(nested, l, args[0], zero)
                                           .getResult());
             })
      .getResult(0);
}

// [..., M, K] x [K, N] as one 2-D matmul over [rows, K], accumulating onto `init` ([rows, N]).
Value matmul(OpBuilder &b, Location loc, Value lhs, Value rhs, Value init, Operation *source) {
  RankedTensorType flat = typeOf(init);
  Value flatLhs = reshapeTo(b, loc, lhs, RankedTensorType::get({flat.getDimSize(0), typeOf(lhs).getShape().back()},
                                                               flat.getElementType()));
  Operation *mm = linalg::MatmulOp::create(b, loc, TypeRange{flat}, ValueRange{flatLhs, rhs},
                                           ValueRange{init});
  carryTile(source, mm);
  return mm->getResult(0);
}

// rows x N: the matmul result with every leading dimension folded into the rows.
RankedTensorType flatResult(RankedTensorType lhs, int64_t n) {
  int64_t rows = 1;
  for (int64_t d : lhs.getShape().drop_back())
    rows *= d;
  return RankedTensorType::get({rows, n}, lhs.getElementType());
}

// `input` with zeros added around the two spatial dimensions, if there is any padding.
Value padSpatial(OpBuilder &b, Location loc, Value input, ArrayRef<int64_t> padding) {
  if (padding[0] == 0 && padding[1] == 0)
    return input;
  RankedTensorType type = typeOf(input);
  SmallVector<int64_t> shape(type.getShape());
  shape[2] += 2 * padding[0];
  shape[3] += 2 * padding[1];
  SmallVector<OpFoldResult> low = {b.getIndexAttr(0), b.getIndexAttr(0), b.getIndexAttr(padding[0]),
                                   b.getIndexAttr(padding[1])};
  Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(type.getElementType()));
  return tensor::PadOp::create(b, loc, RankedTensorType::get(shape, type.getElementType()), input,
                               low, low, zero, /*nofold=*/false);
}

// The scales of a quantize or dequantize as an input of the generic that applies them: a rank-1
// constant indexed by the channel dimension, or nothing when one scale serves the tensor.
struct Scales {
  Value tensor;       // null for a single scale
  AffineMap map;      // how the generic indexes it
  float single = 1.0f;
};

Scales scalesOf(OpBuilder &b, Location loc, ArrayAttr attr, std::optional<int64_t> axis,
                int64_t rank) {
  SmallVector<float> values;
  for (Attribute a : attr)
    values.push_back(cast<FloatAttr>(a).getValue().convertToFloat());
  if (values.size() == 1)
    return {Value(), AffineMap(), values[0]};
  auto type = RankedTensorType::get({static_cast<int64_t>(values.size())}, b.getF32Type());
  Value tensor =
      arith::ConstantOp::create(b, loc, DenseElementsAttr::get(type, ArrayRef<float>(values)));
  AffineMap map = AffineMap::get(rank, 0, {getAffineDimExpr(*axis, b.getContext())}, b.getContext());
  return {tensor, map, 1.0f};
}

// An elementwise generic over `input` (and the scales, if per channel) into `out`.
Value scaledGeneric(OpBuilder &b, Location loc, Value input, Scales scales, RankedTensorType out,
                    function_ref<Value(OpBuilder &, Location, Value x, Value scale)> body) {
  RankedTensorType in = typeOf(input);
  AffineMap id = b.getMultiDimIdentityMap(in.getRank());
  SmallVector<Value> inputs{input};
  SmallVector<AffineMap> maps{id};
  if (scales.tensor) {
    inputs.push_back(scales.tensor);
    maps.push_back(scales.map);
  }
  maps.push_back(id);
  SmallVector<utils::IteratorType> iterators(in.getRank(), utils::IteratorType::parallel);
  return linalg::GenericOp::create(
             b, loc, TypeRange{out}, inputs, ValueRange{emptyLike(b, loc, out)}, maps, iterators,
             [&](OpBuilder &nested, Location l, ValueRange args) {
               Value scale = scales.tensor
                                 ? args[1]
                                 : arith::ConstantOp::create(nested, l, nested.getF32FloatAttr(scales.single))
                                       .getResult();
               linalg::YieldOp::create(nested, l, body(nested, l, args[0], scale));
             })
      .getResult(0);
}

// round(clamp(x / scale, -127, 127)) to i8. The rounding is half to even, done with the magic
// number 1.5 * 2^23: for |v| <= 127 adding it pushes the fraction out of the mantissa, and the
// hardware's round to nearest even does the rest. (No math dialect is needed.)
struct QuantizeLowering : OpConversionPattern<QuantizeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(QuantizeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    RankedTensorType out = typeOf(op.getResult());
    Scales scales = scalesOf(rewriter, op.getLoc(), op.getScale(), op.getAxis(), out.getRank());
    Value q = scaledGeneric(
        rewriter, op.getLoc(), adaptor.getInput(), scales, out,
        [&](OpBuilder &b, Location l, Value x, Value scale) -> Value {
          auto f32 = [&](float v) {
            return arith::ConstantOp::create(b, l, b.getF32FloatAttr(v)).getResult();
          };
          Value v = arith::DivFOp::create(b, l, x, scale);
          v = arith::MaximumFOp::create(b, l, arith::MinimumFOp::create(b, l, v, f32(127.0f)),
                                        f32(-127.0f));
          Value magic = f32(12582912.0f); // 1.5 * 2^23
          v = arith::SubFOp::create(b, l, arith::AddFOp::create(b, l, v, magic), magic);
          return arith::FPToSIOp::create(b, l, b.getI8Type(), v);
        });
    rewriter.replaceOp(op, q);
    return success();
  }
};

// q * scale, as f32.
struct DequantizeLowering : OpConversionPattern<DequantizeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(DequantizeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    RankedTensorType out = typeOf(op.getResult());
    Scales scales = scalesOf(rewriter, op.getLoc(), op.getScale(), op.getAxis(), out.getRank());
    Value x = scaledGeneric(rewriter, op.getLoc(), adaptor.getInput(), scales, out,
                            [&](OpBuilder &b, Location l, Value q, Value scale) -> Value {
                              Value f = arith::SIToFPOp::create(b, l, b.getF32Type(), q);
                              return arith::MulFOp::create(b, l, f, scale);
                            });
    rewriter.replaceOp(op, x);
    return success();
  }
};

// i8 x i8 into i32, as one 2-D matmul over [rows, K] (linalg.matmul casts the operands to the
// accumulator's type, signed).
struct QMatmulLowering : OpConversionPattern<QMatmulOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(QMatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    RankedTensorType out = typeOf(op.getResult());
    RankedTensorType flat8 = flatResult(typeOf(adaptor.getLhs()), out.getShape().back());
    RankedTensorType flat = RankedTensorType::get(flat8.getShape(), out.getElementType());
    Value lhs = reshapeTo(rewriter, loc, adaptor.getLhs(),
                          RankedTensorType::get({flat.getDimSize(0), typeOf(adaptor.getLhs()).getShape().back()},
                                                rewriter.getI8Type()));
    Value init = zeros(rewriter, loc, flat);
    Operation *mm = linalg::MatmulOp::create(rewriter, loc, TypeRange{flat},
                                             ValueRange{lhs, adaptor.getRhs()}, ValueRange{init});
    rewriter.replaceOp(op, reshapeTo(rewriter, loc, mm->getResult(0), out));
    return success();
  }
};

struct ConstLowering : OpConversionPattern<ConstOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ConstOp op, OpAdaptor, ConversionPatternRewriter &rewriter) const override {
    auto value = dyn_cast<TypedAttr>(Attribute(op.getValue()));
    if (!value)
      return rewriter.notifyMatchFailure(op, "the constant has no type");
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, value);
    return success();
  }
};

struct MatmulLowering : OpConversionPattern<MatmulOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(MatmulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    RankedTensorType out = typeOf(op.getResult());
    RankedTensorType flat = flatResult(typeOf(adaptor.getLhs()), out.getShape().back());
    Value init = zeros(rewriter, op.getLoc(), flat);
    Value mm = matmul(rewriter, op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), init, op);
    rewriter.replaceOp(op, reshapeTo(rewriter, op.getLoc(), mm, out));
    return success();
  }
};

struct LinearLowering : OpConversionPattern<LinearOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(LinearOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    RankedTensorType out = typeOf(op.getResult());
    RankedTensorType flat = flatResult(typeOf(adaptor.getInput()), out.getShape().back());
    // The matmul accumulates onto the bias, so there is no separate add.
    Value init = broadcastBias(rewriter, loc, adaptor.getBias(), flat, {0});
    Value result = matmul(rewriter, loc, adaptor.getInput(), adaptor.getWeight(), init, op);
    if (op.getRelu())
      result = relu(rewriter, loc, result);
    rewriter.replaceOp(op, reshapeTo(rewriter, loc, result, out));
    return success();
  }
};

struct AddLowering : OpConversionPattern<AddOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(AddOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    RankedTensorType out = typeOf(op.getResult());
    if (!isa<FloatType>(out.getElementType()))
      return rewriter.notifyMatchFailure(op, "only float elements are lowered");
    Location loc = op.getLoc();
    AffineMap id = rewriter.getMultiDimIdentityMap(out.getRank());
    SmallVector<utils::IteratorType> iterators(out.getRank(), utils::IteratorType::parallel);
    auto generic = linalg::GenericOp::create(
        rewriter, loc, TypeRange{out}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{emptyLike(rewriter, loc, out)},
        ArrayRef<AffineMap>{broadcastMap(typeOf(adaptor.getLhs()), out),
                            broadcastMap(typeOf(adaptor.getRhs()), out), id},
        iterators, [&](OpBuilder &b, Location l, ValueRange args) {
          linalg::YieldOp::create(b, l, arith::AddFOp::create(b, l, args[0], args[1]).getResult());
        });
    rewriter.replaceOp(op, generic.getResult(0));
    return success();
  }
};

struct ReluLowering : OpConversionPattern<ReluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ReluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!isa<FloatType>(typeOf(op.getResult()).getElementType()))
      return rewriter.notifyMatchFailure(op, "only float elements are lowered");
    rewriter.replaceOp(op, relu(rewriter, op.getLoc(), adaptor.getInput()));
    return success();
  }
};

struct TransposeLowering : OpConversionPattern<TransposeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(TransposeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value init = emptyLike(rewriter, op.getLoc(), typeOf(op.getResult()));
    auto transpose = linalg::TransposeOp::create(rewriter, op.getLoc(), adaptor.getInput(), init,
                                                 ArrayRef<int64_t>{1, 0});
    rewriter.replaceOp(op, transpose->getResult(0));
    return success();
  }
};

struct ReshapeLowering : OpConversionPattern<ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ReshapeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(
        op, reshapeTo(rewriter, op.getLoc(), adaptor.getInput(), typeOf(op.getResult())));
    return success();
  }
};

struct Conv2DLowering : OpConversionPattern<Conv2DOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(Conv2DOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    RankedTensorType out = typeOf(op.getResult());
    Value input = padSpatial(rewriter, loc, adaptor.getInput(), op.getPadding());
    // The convolution accumulates onto the bias, copied to every pixel of its channel.
    Value init = adaptor.getBias()
                     ? broadcastBias(rewriter, loc, adaptor.getBias(), out, {0, 2, 3})
                     : zeros(rewriter, loc, out);
    SmallVector<NamedAttribute> attrs = {
        rewriter.getNamedAttr("strides", rewriter.getI64TensorAttr(op.getStrides())),
        rewriter.getNamedAttr("dilations", rewriter.getI64TensorAttr({1, 1}))};
    Operation *conv = linalg::Conv2DNchwFchwOp::create(
        rewriter, loc, TypeRange{out}, ValueRange{input, adaptor.getWeight()}, ValueRange{init},
        attrs);
    carryTile(op, conv);
    rewriter.replaceOp(op, conv->getResult(0));
    return success();
  }
};

// One row per output position, one column per kernel element, read from a zero-padded copy of
// the input: result[(n*OH + oh)*OW + ow, (c*KH + kh)*KW + kw] = padded[n, c, oh*sh + kh, ow*sw + kw].
struct Im2ColLowering : OpConversionPattern<Im2ColOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(Im2ColOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    RankedTensorType out = typeOf(op.getResult());
    ArrayRef<int64_t> kernel = op.getKernel(), strides = op.getStrides();
    RankedTensorType in = typeOf(adaptor.getInput());
    Value padded = padSpatial(rewriter, loc, adaptor.getInput(), op.getPadding());
    int64_t oh = (in.getDimSize(2) + 2 * op.getPadding()[0] - kernel[0]) / strides[0] + 1;
    int64_t ow = (in.getDimSize(3) + 2 * op.getPadding()[1] - kernel[1]) / strides[1] + 1;

    AffineMap id = rewriter.getMultiDimIdentityMap(2);
    SmallVector<utils::IteratorType> iterators(2, utils::IteratorType::parallel);
    auto generic = linalg::GenericOp::create(
        rewriter, loc, TypeRange{out}, ValueRange{}, ValueRange{emptyLike(rewriter, loc, out)},
        ArrayRef<AffineMap>{id}, iterators, [&](OpBuilder &b, Location l, ValueRange) {
          auto cst = [&](int64_t v) { return arith::ConstantIndexOp::create(b, l, v).getResult(); };
          auto div = [&](Value x, int64_t d) { return arith::DivUIOp::create(b, l, x, cst(d)).getResult(); };
          auto rem = [&](Value x, int64_t d) { return arith::RemUIOp::create(b, l, x, cst(d)).getResult(); };
          auto mul = [&](Value x, int64_t m) { return arith::MulIOp::create(b, l, x, cst(m)).getResult(); };
          auto add = [&](Value x, Value y) { return arith::AddIOp::create(b, l, x, y).getResult(); };

          Value row = linalg::IndexOp::create(b, l, 0), col = linalg::IndexOp::create(b, l, 1);
          Value n = div(row, oh * ow), position = rem(row, oh * ow);
          Value y = div(position, ow), x = rem(position, ow);
          Value c = div(col, kernel[0] * kernel[1]), tap = rem(col, kernel[0] * kernel[1]);
          Value ky = div(tap, kernel[1]), kx = rem(tap, kernel[1]);
          Value h = add(mul(y, strides[0]), ky), w = add(mul(x, strides[1]), kx);
          Value value = tensor::ExtractOp::create(b, l, padded, ValueRange{n, c, h, w});
          linalg::YieldOp::create(b, l, value);
        });
    rewriter.replaceOp(op, generic.getResult(0));
    return success();
  }
};

struct ConvertForgeToLinalgPass
    : PassWrapper<ConvertForgeToLinalgPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertForgeToLinalgPass)

  StringRef getArgument() const final { return "convert-forge-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower the forge dialect to linalg, tensor and arith";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect, tensor::TensorDialect>();
  }

  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.addLegalDialect<arith::ArithDialect, linalg::LinalgDialect, tensor::TensorDialect,
                           func::FuncDialect>();
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<ForgeDialect>();
    RewritePatternSet patterns(&getContext());
    patterns.add<ConstLowering, MatmulLowering, LinearLowering, AddLowering, ReluLowering,
                 TransposeLowering, ReshapeLowering, Conv2DLowering, Im2ColLowering,
                 QuantizeLowering, DequantizeLowering, QMatmulLowering>(&getContext());
    if (failed(applyFullConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> forge::createConvertForgeToLinalgPass() {
  return std::make_unique<ConvertForgeToLinalgPass>();
}
