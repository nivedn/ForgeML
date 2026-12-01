// --convert-forge-to-npu: a tiled forge function becomes an npu program.
//
// The input is what --forge-fuse and --forge-tile leave: forge.linear and forge.matmul with a
// forge.tile = [Tm, Tn, Tk], weights that are forge.const or the forge.transpose of one, tensors of
// rank 2. The output is straight-line code on memrefs in DDR: for each output tile of each op,
// the tile's A and B slices are DMA-ed into SRAM buffers and multiplied, the bias and ReLU run on
// the vector unit, and the result is stored. The loops are unrolled: the NPU program has no
// control flow (docs/npu-design.md, "What v1 rules out"), and the SRAM planner needs the buffers
// in the function body.
//
// Order: each K step allocates and loads *after* the matmul of the step before it. The planner
// then reuses the same addresses, so this is single buffering; --npu-double-buffer (T71) moves
// the loads ahead, and forge-npu-pipeline runs it.
//
// DDR is the memref world: the function's tensor arguments become memref arguments, a returned
// tensor becomes an extra memref argument that the last op writes to, every other tensor a
// memref.alloc, every constant a memref.global. A transpose of a constant is done here, at
// compile time, on the constant's data (there is no transposing DMA, and a strided gather would
// cost 13.5x, docs/npu-design.md D3); a bias becomes a global of one row.

#include "Forge/ForgeOps.h"
#include "Npu/NpuConfig.h"
#include "Npu/NpuOps.h"
#include "Npu/NpuPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;

namespace npu {
namespace {

// The values of a constant as floats, in row-major order.
bool floatValues(ElementsAttr attr, std::vector<float> &out) {
  if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
    for (APFloat v : dense.getValues<APFloat>())
      out.push_back(v.convertToFloat());
    return true;
  }
  if (auto resource = dyn_cast<DenseResourceElementsAttr>(attr)) {
    AsmResourceBlob *blob = resource.getRawHandle().getBlob();
    if (!blob || blob->getData().size() != attr.getNumElements() * sizeof(float))
      return false;
    out.resize(attr.getNumElements());
    std::memcpy(out.data(), blob->getData().data(), blob->getData().size());
    return true;
  }
  return false;
}

struct Lowering {
  ModuleOp module;
  func::FuncOp fn;
  OpBuilder b;
  Location loc;
  DenseMap<Value, Value> ddr;                    // tensor value -> its memref in DDR
  DenseMap<int64_t, Value> indices;              // index constants, made once
  DenseMap<std::pair<Operation *, int>, Value> globals; // (const, how it is laid out) -> memref
  int &globalCounter;

  Lowering(ModuleOp m, func::FuncOp f, int &counter)
      : module(m), fn(f), b(f.getContext()), loc(f.getLoc()), globalCounter(counter) {}

  MemRefType ddrType(ArrayRef<int64_t> shape, Type elem = Type()) {
    return MemRefType::get(shape, elem ? elem : b.getF32Type());
  }

  MemRefType sramType(int64_t rows, int64_t cols, Type elem = Type()) {
    return MemRefType::get({rows, cols}, elem ? elem : b.getF32Type(), AffineMap(),
                           b.getI64IntegerAttr(kSramSpace));
  }

  Value index(int64_t v) {
    auto it = indices.find(v);
    if (it != indices.end())
      return it->second;
    return indices[v] = arith::ConstantIndexOp::create(b, loc, v);
  }

  Value sramAlloc(int64_t rows, int64_t cols, Type elem = Type()) {
    return SramAllocOp::create(b, loc, sramType(rows, cols, elem), IntegerAttr());
  }

  // How a constant is laid out in DDR: as it is, as its transpose, or as one row.
  enum Layout { AsIs = 0, Transposed = 1, OneRow = 2 };

  // `matrix` is the shape the constant is read as when it is a reshape of a bigger tensor (an OIHW
  // weight as [O, C*KH*KW]); the data is the same, row-major.
  FailureOr<Value> global(forge::ConstOp c, Layout layout, ArrayRef<int64_t> matrix = {}) {
    auto key = std::make_pair(c.getOperation(), static_cast<int>(layout));
    if (auto it = globals.find(key); it != globals.end())
      return it->second;
    auto type = cast<RankedTensorType>(c.getResult().getType());
    if (!matrix.empty())
      type = RankedTensorType::get(matrix, type.getElementType());
    SmallVector<int64_t> shape(type.getShape());
    if (layout == Transposed)
      std::swap(shape[0], shape[1]);
    else if (layout == OneRow)
      shape = {1, shape[0]};
    auto newType = RankedTensorType::get(shape, type.getElementType());

    ElementsAttr value = c.getValue();
    Attribute initial;
    auto dense = dyn_cast<DenseElementsAttr>(value);
    if (dense && dense.isSplat()) {
      initial = dense.reshape(newType); // every element the same: no data to move
    } else {
      std::vector<float> in, out;
      if (!floatValues(value, in))
        return c.emitError("cannot read the values of this constant");
      if (layout == Transposed) {
        int64_t rows = type.getDimSize(0), cols = type.getDimSize(1);
        out.resize(in.size());
        for (int64_t i = 0; i < rows; ++i)
          for (int64_t j = 0; j < cols; ++j)
            out[j * rows + i] = in[i * cols + j];
      } else {
        out = in;
      }
      initial = DenseElementsAttr::get(newType, ArrayRef<float>(out));
    }

    std::string name = "forge_const_" + std::to_string(globalCounter++);
    OpBuilder mb(module.getContext());
    mb.setInsertionPointToStart(module.getBody());
    memref::GlobalOp::create(mb, c.getLoc(), name, mb.getStringAttr("private"),
                             ddrType(shape), initial, /*constant=*/true, IntegerAttr());
    Value v = memref::GetGlobalOp::create(b, c.getLoc(), ddrType(shape), name);
    return globals[key] = v;
  }

  // The DDR memref that holds `v`, as the matmul wants it. `weight` values may be the
  // transpose of a constant, which is done here.
  FailureOr<Value> operand(Value v, Operation *user, StringRef what) {
    if (auto it = ddr.find(v); it != ddr.end())
      return it->second;
    if (auto c = v.getDefiningOp<forge::ConstOp>())
      return global(c, AsIs);
    if (auto im = v.getDefiningOp<forge::Im2ColOp>())
      return im2col(im);
    if (auto t = v.getDefiningOp<forge::TransposeOp>()) {
      if (auto c = t.getInput().getDefiningOp<forge::ConstOp>())
        return global(c, Transposed);
      if (auto rs = t.getInput().getDefiningOp<forge::ReshapeOp>())
        if (auto c = rs.getInput().getDefiningOp<forge::ConstOp>())
          return global(c, Transposed, cast<RankedTensorType>(rs.getResult().getType()).getShape());
      return user->emitError(what) << " is the transpose of a value known only at run time; the "
                                      "NPU has no transposing DMA, so only transposes of constants "
                                      "are supported";
    }
    if (v.getDefiningOp<forge::ReshapeOp>())
      return user->emitError(what) << " is a reshape of a run-time value: the NPU has no transposing "
                                      "DMA, so a convolution's result can feed another convolution "
                                      "or be returned, nothing else";
    return user->emitError(what) << " is not in DDR yet";
  }

  // A tensor [1, C, H, W] that is a view of a matrix [H*W, C] the matmul of a convolution wrote:
  // reshape(transpose(matrix)). Its pixels are rows in DDR; nothing moves until a consumer needs
  // another layout.
  struct Image {
    Value pixels; // the DDR memref [H*W, C]
    int64_t c, h, w;
  };

  std::optional<Image> imageView(Value v) {
    auto rs = v.getDefiningOp<forge::ReshapeOp>();
    if (!rs)
      return std::nullopt;
    auto tr = rs.getInput().getDefiningOp<forge::TransposeOp>();
    auto out = cast<RankedTensorType>(rs.getResult().getType());
    if (!tr || out.getRank() != 4 || out.getDimSize(0) != 1)
      return std::nullopt;
    auto it = ddr.find(tr.getInput());
    if (it == ddr.end())
      return std::nullopt; // not a matmul result already emitted
    return Image{it->second, out.getDimSize(1), out.getDimSize(2), out.getDimSize(3)};
  }

  // The im2col matrix of a convolution's input, built in DDR by the host (T79).
  FailureOr<Value> im2col(forge::Im2ColOp im) {
    // an argument's type is already the memref: the tensor type was kept
    auto known = argTypes.find(im.getInput());
    auto in = known != argTypes.end() ? known->second
                                      : cast<RankedTensorType>(im.getInput().getType());
    auto out = cast<RankedTensorType>(im.getResult().getType());
    Value source;
    StringRef layout;
    std::optional<Image> image = imageView(im.getInput());
    if (auto it = ddr.find(im.getInput()); it != ddr.end() && in.getRank() == 4) {
      source = it->second; // an argument: NCHW, as [C*H, W]
      layout = "nchw";
    } else if (image) {
      source = image->pixels;
      layout = "pixels";
    } else {
      return im.emitError("the input of a convolution must be the function's image or the "
                          "result of another convolution (it is laid out for the host's im2col)");
    }
    int64_t c = in.getDimSize(1), h = in.getDimSize(2), w = in.getDimSize(3);
    Value cols = memref::AllocOp::create(b, loc, ddrType(out.getShape()));
    HostIm2ColOp::create(b, loc, source, cols, b.getDenseI64ArrayAttr({c, h, w}),
                         b.getDenseI64ArrayAttr(im.getKernel()),
                         b.getDenseI64ArrayAttr(im.getStrides()),
                         b.getDenseI64ArrayAttr(im.getPadding()), b.getStringAttr(layout))
        ->setAttr(kOriginAttr, b.getStringAttr(origin));
    return ddr[im.getResult()] = cols;
  }

  DenseMap<Value, RankedTensorType> argTypes; // of the function's arguments, before they became memrefs
  std::string origin; // of the matmul being emitted: also tags the host ops it needs

  // C[M,N] = A[M,K] B[K,N] (+ bias, relu), tile by tile. Returns failure for a bad tile.
  // Every op that takes time carries `npu.origin = "forge.matmul#2"`: the forge op it came from and
  // that op's position among the matmuls and linears of the function, so the simulator can sum its
  // counters per forge op (docs/npu-design.md, D4).
  template <typename OpT, typename... Args> void emit(StringRef origin, Args... args) {
    OpT::create(b, loc, args...)->setAttr(kOriginAttr, b.getStringAttr(origin));
  }

  LogicalResult emitMatmul(Operation *op, StringRef origin, Value a, Value w, Value bias,
                           bool relu, Value dest) {
    auto tileAttr = op->getAttrOfType<DenseI64ArrayAttr>("forge.tile");
    if (!tileAttr || tileAttr.size() != 3)
      return op->emitError("no tile: run --forge-tile first (with min-tile=32 for the NPU)");
    ArrayRef<int64_t> tile = tileAttr.asArrayRef();
    auto at = cast<MemRefType>(a.getType()), wt = cast<MemRefType>(w.getType());
    int64_t M = at.getDimSize(0), K = at.getDimSize(1), N = wt.getDimSize(1);
    for (int64_t t : tile)
      if (t < 1)
        return op->emitError("tile sizes must be positive");

    for (int64_t m0 = 0; m0 < M; m0 += tile[0]) {
      int64_t em = std::min(tile[0], M - m0);
      for (int64_t n0 = 0; n0 < N; n0 += tile[1]) {
        int64_t en = std::min(tile[1], N - n0);
        Value c = sramAlloc(em, en);
        for (int64_t k0 = 0; k0 < K; k0 += tile[2]) {
          int64_t ek = std::min(tile[2], K - k0);
          Value as = sramAlloc(em, ek), bs = sramAlloc(ek, en);
          emit<DmaLoadOp>(origin, a, index(m0), index(k0), as);
          emit<DmaLoadOp>(origin, w, index(k0), index(n0), bs);
          emit<MatmulTileOp>(origin, as, bs, c,
                             /*accumulate=*/k0 > 0 ? b.getUnitAttr() : UnitAttr());
        }
        if (bias) {
          Value bs = sramAlloc(1, en);
          emit<DmaLoadOp>(origin, bias, index(0), index(n0), bs);
          emit<EltwiseOp>(origin, EltwiseKind::BiasAdd, c, bs);
        }
        if (relu)
          emit<EltwiseOp>(origin, EltwiseKind::Relu, c, Value());
        emit<DmaStoreOp>(origin, c, dest, index(m0), index(n0));
      }
    }
    return success();
  }

  // ---- INT8 (T81): quantize, qmatmul, dequantize, bias, relu, and the next layer's quantize.

  // What forge-quantize leaves for one layer, as one unit: the matrix unit multiplies i8 tiles into
  // an i32 accumulator, and the vector unit turns that into f32 (dequantize, bias, relu) and, when
  // the next op is a quantize, back into i8 before the store (the requantize), so the activation
  // goes to DDR as one byte an element.
  struct QGroup {
    forge::QMatmulOp q;
    forge::DequantizeOp deq;
    forge::AddOp add;
    forge::ReluOp relu;
    Value out;                 // the f32 result of the group
    forge::QuantizeOp next;    // the quantize that is out's only user, if any
  };
  SmallVector<QGroup> qgroups;
  DenseSet<Operation *> inGroup;
  DenseSet<Value> groupOutputs;

  LogicalResult matchQGroups(Block &body) {
    for (Operation &op : body) {
      auto q = dyn_cast<forge::QMatmulOp>(op);
      if (!q)
        continue;
      QGroup g{q, {}, {}, {}, {}, {}};
      if (!q.getLhs().getDefiningOp<forge::QuantizeOp>())
        return q.emitError("the lhs of a qmatmul must come from forge.quantize on the NPU");
      if (!q.getRhs().getDefiningOp<forge::ConstOp>())
        return q.emitError("the rhs of a qmatmul must be a constant: it is DMA-ed from DDR");
      auto only = [](Value v) { return v.hasOneUse() ? *v.getUsers().begin() : nullptr; };
      g.deq = dyn_cast_or_null<forge::DequantizeOp>(only(q.getResult()));
      if (!g.deq)
        return q.emitError("a qmatmul must be followed by forge.dequantize alone");
      int64_t n = cast<RankedTensorType>(q.getResult().getType()).getDimSize(1);
      if (static_cast<int64_t>(g.deq.getScale().size()) != n && g.deq.getScale().size() != 1)
        return g.deq.emitError("the scales must be one per column, or one for all");
      g.out = g.deq.getResult();
      inGroup.insert(q);
      inGroup.insert(g.deq);
      if (auto add = dyn_cast_or_null<forge::AddOp>(only(g.out))) {
        auto bias = add.getRhs().getDefiningOp<forge::ConstOp>();
        auto t = bias ? dyn_cast<RankedTensorType>(bias.getResult().getType()) : RankedTensorType();
        if (add.getLhs() != g.out || !t || t.getRank() != 1 || t.getDimSize(0) != n)
          return add.emitError("the bias after a qmatmul must be a constant vector of the output size");
        g.add = add;
        g.out = add.getResult();
        inGroup.insert(add);
      }
      if (auto relu = dyn_cast_or_null<forge::ReluOp>(only(g.out))) {
        g.relu = relu;
        g.out = relu.getResult();
        inGroup.insert(relu);
      }
      if (auto next = dyn_cast_or_null<forge::QuantizeOp>(only(g.out))) {
        if (next.getScale().size() != 1)
          return next.emitError("the activation scale must be a single one on the NPU");
        g.next = next;
      } else {
        groupOutputs.insert(g.out);
      }
      qgroups.push_back(g);
    }
    return success();
  }

  // An i8 constant [K, N] as a DDR global.
  FailureOr<Value> int8Global(forge::ConstOp c) {
    auto key = std::make_pair(c.getOperation(), 3);
    if (auto it = globals.find(key); it != globals.end())
      return it->second;
    auto type = cast<RankedTensorType>(c.getResult().getType());
    auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
    if (!dense || !type.getElementType().isInteger(8))
      return c.emitError("cannot read the values of this i8 constant");
    std::string name = "forge_const_" + std::to_string(globalCounter++);
    OpBuilder mb(module.getContext());
    mb.setInsertionPointToStart(module.getBody());
    MemRefType t = ddrType(type.getShape(), b.getIntegerType(8));
    memref::GlobalOp::create(mb, c.getLoc(), name, mb.getStringAttr("private"), t, dense,
                             /*constant=*/true, IntegerAttr());
    return globals[key] = memref::GetGlobalOp::create(b, c.getLoc(), t, name);
  }

  // The per-column scales of a dequantize as an f32 row of DDR.
  Value scaleRow(forge::DequantizeOp d, int64_t n) {
    SmallVector<float> values;
    for (Attribute a : d.getScale())
      values.push_back(cast<FloatAttr>(a).getValue().convertToFloat());
    values.resize(n, values[0]); // one scale for all columns
    auto type = RankedTensorType::get({1, n}, b.getF32Type());
    std::string name = "forge_const_" + std::to_string(globalCounter++);
    OpBuilder mb(module.getContext());
    mb.setInsertionPointToStart(module.getBody());
    memref::GlobalOp::create(mb, d.getLoc(), name, mb.getStringAttr("private"), ddrType({1, n}),
                             DenseElementsAttr::get(type, ArrayRef<float>(values)),
                             /*constant=*/true, IntegerAttr());
    return memref::GetGlobalOp::create(b, d.getLoc(), ddrType({1, n}), name);
  }

  LogicalResult emitQGroup(QGroup g, StringRef origin) {
    auto tileAttr = g.q->getAttrOfType<DenseI64ArrayAttr>("forge.tile");
    if (!tileAttr || tileAttr.size() != 3)
      return g.q.emitError("no tile: run --forge-tile first (with min-tile=32 for the NPU)");
    ArrayRef<int64_t> tile = tileAttr.asArrayRef();
    for (int64_t t : tile)
      if (t < 1)
        return g.q.emitError("tile sizes must be positive");
    auto xq = g.q.getLhs().getDefiningOp<forge::QuantizeOp>();
    auto a = ddr.find(xq.getResult());
    if (a == ddr.end())
      return g.q.emitError("the quantized input is not in DDR");
    FailureOr<Value> w = int8Global(g.q.getRhs().getDefiningOp<forge::ConstOp>());
    if (failed(w))
      return failure();
    int64_t M = cast<MemRefType>(a->second.getType()).getDimSize(0);
    int64_t K = cast<MemRefType>(a->second.getType()).getDimSize(1);
    int64_t N = cast<MemRefType>(w->getType()).getDimSize(1);
    Value scales = scaleRow(g.deq, N);
    Value bias;
    if (g.add) {
      FailureOr<Value> bv = global(g.add.getRhs().getDefiningOp<forge::ConstOp>(), OneRow);
      if (failed(bv))
        return failure();
      bias = *bv;
    }
    Type i8 = b.getIntegerType(8), i32 = b.getIntegerType(32);
    Value dest;
    float nextScale = 1.0f;
    if (g.next) {
      dest = ddr[g.next.getResult()] = memref::AllocOp::create(b, loc, ddrType({M, N}, i8));
      nextScale = cast<FloatAttr>(g.next.getScale()[0]).getValue().convertToFloat();
    } else {
      dest = destination(g.out);
    }

    for (int64_t m0 = 0; m0 < M; m0 += tile[0]) {
      int64_t em = std::min(tile[0], M - m0);
      for (int64_t n0 = 0; n0 < N; n0 += tile[1]) {
        int64_t en = std::min(tile[1], N - n0);
        Value acc = sramAlloc(em, en, i32);
        for (int64_t k0 = 0; k0 < K; k0 += tile[2]) {
          int64_t ek = std::min(tile[2], K - k0);
          Value as = sramAlloc(em, ek, i8), bs = sramAlloc(ek, en, i8);
          emit<DmaLoadOp>(origin, a->second, index(m0), index(k0), as);
          emit<DmaLoadOp>(origin, *w, index(k0), index(n0), bs);
          emit<MatmulTileOp>(origin, as, bs, acc,
                             /*accumulate=*/k0 > 0 ? b.getUnitAttr() : UnitAttr());
        }
        Value sc = sramAlloc(1, en), y = sramAlloc(em, en);
        emit<DmaLoadOp>(origin, scales, index(0), index(n0), sc);
        emit<DequantizeOp>(origin, acc, sc, y);
        if (bias) {
          Value bs = sramAlloc(1, en);
          emit<DmaLoadOp>(origin, bias, index(0), index(n0), bs);
          emit<EltwiseOp>(origin, EltwiseKind::BiasAdd, y, bs);
        }
        if (g.relu)
          emit<EltwiseOp>(origin, EltwiseKind::Relu, y, Value());
        if (g.next) {
          Value q = sramAlloc(em, en, i8);
          emit<QuantizeOp>(origin, y, q, b.getF32FloatAttr(nextScale));
          emit<DmaStoreOp>(origin, q, dest, index(m0), index(n0));
        } else {
          emit<DmaStoreOp>(origin, y, dest, index(m0), index(n0));
        }
      }
    }
    return success();
  }

  // A quantize that is not the epilogue of a layer (the model's input, say): the vector unit, one
  // block of rows at a time, f32 in and i8 out.
  LogicalResult emitQuantize(forge::QuantizeOp op, StringRef origin) {
    auto in = ddr.find(op.getInput());
    if (in == ddr.end())
      return op.emitError("the input of a quantize must be in DDR");
    if (op.getScale().size() != 1)
      return op.emitError("the activation scale must be a single one on the NPU");
    float scale = cast<FloatAttr>(op.getScale()[0]).getValue().convertToFloat();
    int64_t M = cast<MemRefType>(in->second.getType()).getDimSize(0);
    int64_t K = cast<MemRefType>(in->second.getType()).getDimSize(1);
    Type i8 = b.getIntegerType(8);
    Value out = ddr[op.getResult()] = memref::AllocOp::create(b, loc, ddrType({M, K}, i8));
    // 5 bytes an element in the SRAM (the f32 and the i8), within the staged budget
    int64_t cols = std::min<int64_t>(K, kStagedBudget / 5);
    int64_t rows = std::min<int64_t>(M, std::max<int64_t>(1, kStagedBudget / 5 / cols));
    for (int64_t m0 = 0; m0 < M; m0 += rows) {
      int64_t em = std::min(rows, M - m0);
      for (int64_t k0 = 0; k0 < K; k0 += cols) {
        int64_t ek = std::min(cols, K - k0);
        Value x = sramAlloc(em, ek), q = sramAlloc(em, ek, i8);
        emit<DmaLoadOp>(origin, in->second, index(m0), index(k0), x);
        emit<QuantizeOp>(origin, x, q, b.getF32FloatAttr(scale));
        emit<DmaStoreOp>(origin, q, out, index(m0), index(k0));
      }
    }
    return success();
  }

  LogicalResult check2d(Operation *op, Value v, StringRef what) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || !t.hasStaticShape() || !t.getElementType().isF32())
      return op->emitError(what) << " must be a static f32 tensor on the NPU, got " << v.getType();
    if (t.getRank() != 2)
      return op->emitError(what) << " must have rank 2 on the NPU, got " << t;
    return success();
  }

  // The shape of the DDR matrix that holds a tensor: a matrix as it is, one image [1, C, H, W]
  // as [C*H, W] (the layout of NCHW, what the host's im2col reads).
  static SmallVector<int64_t> ddrShape(RankedTensorType t) {
    if (t.getRank() == 4)
      return {t.getDimSize(1) * t.getDimSize(2), t.getDimSize(3)};
    return SmallVector<int64_t>(t.getShape());
  }

  LogicalResult checkImage(Operation *op, Value v, StringRef what) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (t && t.getRank() == 4 && t.hasStaticShape() && t.getElementType().isF32()) {
      if (t.getDimSize(0) != 1)
        return op->emitError(what) << " must be one image (N = 1) on the NPU, got " << t;
      return success();
    }
    return check2d(op, v, what);
  }

  // reshape(transpose(matmul result)) to [1, C, H, W]: what a convolution leaves behind.
  static bool isImageResult(Value v) {
    auto rs = v.getDefiningOp<forge::ReshapeOp>();
    auto tr = rs ? rs.getInput().getDefiningOp<forge::TransposeOp>() : forge::TransposeOp();
    if (!tr)
      return false;
    auto t = cast<RankedTensorType>(v.getType());
    return t.getRank() == 4 && t.getDimSize(0) == 1 &&
           (tr.getInput().getDefiningOp<forge::LinearOp>() ||
            tr.getInput().getDefiningOp<forge::MatmulOp>());
  }

  // relu(reshape(transpose(x))) = reshape(transpose(relu(x))): a convolution's ReLU is applied to
  // the image, one layout away from the matmul it can join. Move it onto the linear.
  void commuteRelus(Block &body) {
    SmallVector<forge::ReluOp> relus;
    for (Operation &op : body)
      if (auto r = dyn_cast<forge::ReluOp>(op))
        relus.push_back(r);
    for (forge::ReluOp r : relus) {
      auto rs = r.getInput().getDefiningOp<forge::ReshapeOp>();
      auto tr = rs ? rs.getInput().getDefiningOp<forge::TransposeOp>() : forge::TransposeOp();
      auto lin = tr ? tr.getInput().getDefiningOp<forge::LinearOp>() : forge::LinearOp();
      if (!lin || !lin.getResult().hasOneUse() || !tr.getResult().hasOneUse() ||
          !rs.getResult().hasOneUse())
        continue;
      lin->setAttr("relu", UnitAttr::get(lin.getContext()));
      r.getResult().replaceAllUsesWith(r.getInput());
      r->erase();
    }
  }

  LogicalResult run() {
    if (fn.getBody().empty())
      return success();
    if (!fn.getBody().hasOneBlock())
      return fn.emitError("the function body must be one block");
    Block &body = fn.getBody().front();
    auto ret = dyn_cast<func::ReturnOp>(body.getTerminator());
    if (!ret)
      return fn.emitError("expects a func.return");

    commuteRelus(body);
    if (failed(matchQGroups(body)))
      return failure();

    // Check everything before changing anything.
    for (Operation &op : body) {
      if (isa<forge::ConstOp, forge::TransposeOp, forge::ReshapeOp, forge::Im2ColOp,
              forge::QuantizeOp, func::ReturnOp>(op) ||
          inGroup.contains(&op))
        continue;
      if (auto linear = dyn_cast<forge::LinearOp>(op)) {
        if (failed(check2d(&op, linear.getInput(), "the input")) ||
            failed(check2d(&op, linear.getWeight(), "the weight")) ||
            failed(check2d(&op, linear.getResult(), "the result")))
          return failure();
        if (!linear.getBias().getDefiningOp<forge::ConstOp>())
          return op.emitError("the bias must be a constant: it is DMA-ed as a row of DDR");
        continue;
      }
      if (auto matmul = dyn_cast<forge::MatmulOp>(op)) {
        if (failed(check2d(&op, matmul.getLhs(), "the lhs")) ||
            failed(check2d(&op, matmul.getRhs(), "the rhs")) ||
            failed(check2d(&op, matmul.getResult(), "the result")))
          return failure();
        continue;
      }
      StringRef name = op.getName().getStringRef();
      return op.emitError(name) << " is not supported on the NPU"
                                << (isa<forge::AddOp, forge::ReluOp>(op)
                                        ? " by itself: run --forge-fuse so it joins a matmul"
                                    : isa<forge::Conv2DOp>(op)
                                        ? " (--forge-im2col rewrites a single image only)"
                                        : "");
    }
    for (Value v : ret.getOperands()) {
      if (!v.getDefiningOp<forge::LinearOp>() && !v.getDefiningOp<forge::MatmulOp>() &&
          !isImageResult(v) && !groupOutputs.contains(v))
        return ret.emitError("a returned value must be the result of a matmul, a linear or a "
                             "convolution");
    }
    for (size_t i = 0; i < ret.getNumOperands(); ++i)
      for (size_t j = 0; j < i; ++j)
        if (ret.getOperand(i) == ret.getOperand(j))
          return ret.emitError("the same value is returned twice");
    for (BlockArgument arg : body.getArguments())
      if (failed(checkImage(fn, arg, "an argument")))
        return failure();

    // Arguments become memrefs; each result becomes a memref argument after them.
    SmallVector<Type> inputs;
    for (BlockArgument arg : body.getArguments()) {
      auto t = cast<RankedTensorType>(arg.getType());
      argTypes.insert({arg, t});
      arg.setType(ddrType(ddrShape(t)));
      ddr[arg] = arg;
      inputs.push_back(arg.getType());
    }
    for (Value v : ret.getOperands()) {
      auto t = cast<RankedTensorType>(v.getType());
      BlockArgument out = body.addArgument(ddrType(ddrShape(t)), fn.getLoc());
      ddr[v] = out;
      inputs.push_back(out.getType());
    }
    fn.setType(FunctionType::get(fn.getContext(), inputs, {}));

    b.setInsertionPointToStart(&body);
    int computeOps = 0;
    for (Operation &op : body) {
      if (auto linear = dyn_cast<forge::LinearOp>(op)) {
        origin = std::string(linear.getInput().getDefiningOp<forge::Im2ColOp>() ? "forge.conv2d#"
                                                                                 : "forge.linear#") +
                 std::to_string(computeOps++);
        FailureOr<Value> a = operand(linear.getInput(), &op, "the input");
        FailureOr<Value> w = operand(linear.getWeight(), &op, "the weight");
        FailureOr<Value> bias =
            global(cast<forge::ConstOp>(linear.getBias().getDefiningOp()), OneRow);
        if (failed(a) || failed(w) || failed(bias))
          return failure();
        Value dest = destination(linear.getResult());
        if (failed(emitMatmul(&op, origin, *a, *w, *bias, linear.getRelu(), dest)))
          return failure();
      } else if (auto matmul = dyn_cast<forge::MatmulOp>(op)) {
        origin = std::string(matmul.getLhs().getDefiningOp<forge::Im2ColOp>() ? "forge.conv2d#"
                                                                                : "forge.matmul#") +
                 std::to_string(computeOps++);
        FailureOr<Value> a = operand(matmul.getLhs(), &op, "the lhs");
        FailureOr<Value> w = operand(matmul.getRhs(), &op, "the rhs");
        if (failed(a) || failed(w))
          return failure();
        Value dest = destination(matmul.getResult());
        if (failed(emitMatmul(&op, origin, *a, *w, Value(), false, dest)))
          return failure();
      } else if (auto q = dyn_cast<forge::QMatmulOp>(op)) {
        origin = "forge.qlinear#" + std::to_string(computeOps++);
        for (const QGroup &g : qgroups)
          if (g.q == q && failed(emitQGroup(g, origin)))
            return failure();
      } else if (auto qt = dyn_cast<forge::QuantizeOp>(op)) {
        if (!ddr.count(qt.getResult())) {
          origin = "forge.quantize#" + std::to_string(computeOps++);
          if (failed(emitQuantize(qt, origin)))
            return failure();
        }
      } else if (auto rs = dyn_cast<forge::ReshapeOp>(op)) {
        // A convolution's result that is returned: the host lays its pixels out as NCHW.
        if (auto out = ddr.find(rs.getResult()); out != ddr.end() && isImageResult(rs.getResult())) {
          auto tr = rs.getInput().getDefiningOp<forge::TransposeOp>();
          auto t = cast<RankedTensorType>(rs.getResult().getType());
          HostToNchwOp::create(b, loc, ddr[tr.getInput()], out->second,
                               b.getDenseI64ArrayAttr({t.getDimSize(1), t.getDimSize(2),
                                                       t.getDimSize(3)}))
              ->setAttr(kOriginAttr, b.getStringAttr("host.to_nchw"));
        }
      }
    }
    func::ReturnOp::create(b, ret.getLoc());

    // The forge ops are dead now; erase them users first.
    SmallVector<Operation *> old;
    for (Operation &op : body)
      if (op.getDialect() == ret->getDialect() ? false : isa<forge::ForgeDialect>(op.getDialect()))
        old.push_back(&op);
    ret->erase();
    for (Operation *op : llvm::reverse(old))
      op->erase();
    return success();
  }

  // Where a result is written: the output argument if it is returned, else a fresh DDR buffer.
  Value destination(Value result) {
    auto it = ddr.find(result);
    if (it != ddr.end())
      return it->second;
    auto t = cast<RankedTensorType>(result.getType());
    return ddr[result] = memref::AllocOp::create(b, loc, ddrType(t.getShape()));
  }
};

struct ConvertForgeToNpuPass : PassWrapper<ConvertForgeToNpuPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertForgeToNpuPass)

  StringRef getArgument() const final { return "convert-forge-to-npu"; }
  StringRef getDescription() const final {
    return "Lower tiled forge.linear and forge.matmul to npu ops on memrefs";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<NpuDialect, memref::MemRefDialect, arith::ArithDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    int counter = 0;
    for (func::FuncOp fn : llvm::make_early_inc_range(getOperation().getOps<func::FuncOp>())) {
      Lowering lowering(getOperation(), fn, counter);
      if (failed(lowering.run()))
        return signalPassFailure();
    }
  }
};

} // namespace

void registerConvertForgeToNpuPass() {
  PassRegistration<ConvertForgeToNpuPass>();
  // forge-npu-pipeline: im2col, fuse, tile for this machine, lower, double buffer, plan the SRAM, check it.
  PassPipelineRegistration<>(
      "forge-npu-pipeline",
      "Fuse, tile for the NPU's SRAM and matrix unit, lower to npu ops, double buffer, plan and check the SRAM",
      [](OpPassManager &pm) {
        std::string text = "func.func(forge-im2col,forge-fuse,forge-tile{budget=" + std::to_string(kStagedBudget) +
                           " acc-budget=" + std::to_string(kAccBudget) + " min-tile=" +
                           std::to_string(kMatrixUnit) + "}),convert-forge-to-npu,"
                           "func.func(npu-double-buffer,npu-plan-sram,npu-verify-sram)";
        if (failed(parsePassPipeline(text, pm)))
          llvm::report_fatal_error("the text of forge-npu-pipeline does not parse");
      });
}

} // namespace npu
