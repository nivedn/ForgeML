// --forge-quantize: the matmuls and linears with constant weights run in int8 (T80).
//
//   linear(x, W, b)  ->  q  = quantize(x, s_x)
//                        acc = qmatmul(q, Wq)                       i8 x i8 -> i32, exact
//                        y  = dequantize(acc, s_x * s_w[n])
//                        y + b, then relu if the linear had it
//
// The weights are quantized here, at compile time, per output channel and symmetric:
// s_w[n] = max over k of |W[k, n]| / 127, Wq = round(W / s_w) (half to even, within [-127, 127]).
// The scale of an activation cannot be read off the program: it comes from calibration, the
// largest value each op's input took on some sample inputs, and is given as the option
// `act-scales`, one per quantizable op in the order they appear. The arithmetic is float32 with
// the operations in the order of python/src/forge_importer/quantize.py, which a test requires to
// give the same bits.

#include "Forge/ForgeOps.h"
#include "log/forge_log.h"
#include "Forge/ForgePasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include <cmath>
#include <cstring>

using namespace mlir;
using namespace forge;

namespace {

// The values of an f32 constant, row-major.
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

// A weight [K, N] that is a constant, or the transpose of one (a PyTorch weight is [N, K]), with a
// reshape in between for a convolution's [O, C, KH, KW]. `data` is [K, N] row-major.
struct Weight {
  std::vector<float> data;
  int64_t k = 0, n = 0;
};

std::optional<Weight> constantWeight(Value w) {
  bool transposed = false;
  Value v = w;
  if (auto t = v.getDefiningOp<TransposeOp>()) {
    transposed = true;
    v = t.getInput();
  }
  Value shaped = v; // what has the 2-D shape
  if (auto r = v.getDefiningOp<ReshapeOp>())
    v = r.getInput();
  auto c = v.getDefiningOp<ConstOp>();
  auto type = dyn_cast<RankedTensorType>(shaped.getType());
  if (!c || !type || type.getRank() != 2 || !type.getElementType().isF32())
    return std::nullopt;
  std::vector<float> in;
  if (!floatValues(c.getValue(), in) || static_cast<int64_t>(in.size()) != type.getNumElements())
    return std::nullopt;
  int64_t rows = type.getDimSize(0), cols = type.getDimSize(1);
  Weight out;
  if (!transposed) {
    out = {std::move(in), rows, cols};
  } else {
    out.k = cols, out.n = rows, out.data.resize(in.size());
    for (int64_t i = 0; i < rows; ++i)
      for (int64_t j = 0; j < cols; ++j)
        out.data[j * rows + i] = in[i * cols + j];
  }
  return out;
}

// round(clamp(v, -127, 127)), half to even, in float.
int8_t toInt8(float v) {
  v = std::fmax(std::fmin(v, 127.0f), -127.0f);
  return static_cast<int8_t>(std::nearbyintf(v));
}

struct QuantizePass : PassWrapper<QuantizePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(QuantizePass)

  QuantizePass() = default;
  QuantizePass(const QuantizePass &other) : PassWrapper(other) {}

  ListOption<double> actScales{*this, "act-scales",
                               llvm::cl::desc("Activation scale of the input of each quantizable "
                                              "op, in program order (from calibration)")};

  StringRef getArgument() const final { return "forge-quantize"; }
  StringRef getDescription() const final {
    return "Run matmuls and linears with constant weights in int8 (per-channel weights)";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ForgeDialect>();
  }

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    SmallVector<Operation *> ops;
    fn.walk([&](Operation *op) {
      if (auto l = dyn_cast<LinearOp>(op)) {
        if (constantWeight(l.getWeight()))
          ops.push_back(op);
      } else if (auto m = dyn_cast<MatmulOp>(op)) {
        auto lhs = dyn_cast<RankedTensorType>(m.getLhs().getType());
        if (lhs && lhs.getElementType().isF32() && constantWeight(m.getRhs()))
          ops.push_back(op);
      }
    });
    if (ops.empty())
      return;
    if (actScales.size() != ops.size()) {
      fn.emitError("--forge-quantize needs one activation scale for each of the ")
          << ops.size() << " ops with constant weights, in program order, and got "
          << actScales.size() << " (act-scales)";
      return signalPassFailure();
    }
    for (size_t i = 0; i < ops.size(); ++i) {
      float s = static_cast<float>(actScales[i]);
      if (!(s > 0) || !std::isfinite(s)) {
        ops[i]->emitError("the activation scale must be a finite number greater than zero, got ")
            << s;
        return signalPassFailure();
      }
      FORGE_LOG(Info, "quantize") << "@" << fn.getName().str() << " " << ops[i]->getName().getStringRef().str()
                                  << " -> int8, activation_scale=" << s;
      rewrite(ops[i], s);
    }
  }

  void rewrite(Operation *op, float sx) {
    auto linear = dyn_cast<LinearOp>(op);
    Value x = linear ? linear.getInput() : cast<MatmulOp>(op).getLhs();
    Value weightValue = linear ? linear.getWeight() : cast<MatmulOp>(op).getRhs();
    Weight w = *constantWeight(weightValue);
    auto xType = cast<RankedTensorType>(x.getType());
    auto outType = cast<RankedTensorType>(op->getResult(0).getType());
    OpBuilder b(op);
    Location loc = op->getLoc();

    // Per output channel: s_w[n] = max |W[:, n]| / 127 (1 for an all-zero channel).
    std::vector<float> sw(w.n, 1.0f), combined(w.n);
    for (int64_t n = 0; n < w.n; ++n) {
      float m = 0.0f;
      for (int64_t k = 0; k < w.k; ++k)
        m = std::fmax(m, std::fabs(w.data[k * w.n + n]));
      if (m > 0.0f)
        sw[n] = m / 127.0f;
      combined[n] = sx * sw[n];
    }
    std::vector<int8_t> q(w.data.size());
    for (int64_t k = 0; k < w.k; ++k)
      for (int64_t n = 0; n < w.n; ++n)
        q[k * w.n + n] = toInt8(w.data[k * w.n + n] / sw[n]);

    Type i8 = b.getIntegerType(8), i32 = b.getIntegerType(32);
    auto wType = RankedTensorType::get({w.k, w.n}, i8);
    auto xq = QuantizeOp::create(b, loc, RankedTensorType::get(xType.getShape(), i8), x,
                                 b.getF32ArrayAttr({sx}), IntegerAttr());
    Value wq = ConstOp::create(b, loc, wType, DenseElementsAttr::get(wType, ArrayRef<int8_t>(q)));
    auto acc = QMatmulOp::create(b, loc, RankedTensorType::get(outType.getShape(), i32), xq, wq);
    // one output channel is one scale for the whole tensor: no axis
    IntegerAttr axis = w.n > 1 ? b.getI64IntegerAttr(outType.getRank() - 1) : IntegerAttr();
    Value y = DequantizeOp::create(b, loc, outType, acc, b.getF32ArrayAttr(combined), axis);
    if (linear) {
      y = AddOp::create(b, loc, outType, y, linear.getBias());
      if (linear.getRelu())
        y = ReluOp::create(b, loc, y);
    }
    op->getResult(0).replaceAllUsesWith(y);
    op->erase();
    // the float weight and its transpose or reshape are dead now
    for (Value v = weightValue; v;) {
      Operation *def = v.getDefiningOp();
      if (!def || !def->use_empty() || !isa<TransposeOp, ReshapeOp, ConstOp>(def))
        break;
      Value next = def->getNumOperands() ? def->getOperand(0) : Value();
      def->erase();
      v = next;
    }
  }
};

} // namespace

void forge::registerQuantizePass() { PassRegistration<QuantizePass>(); }
