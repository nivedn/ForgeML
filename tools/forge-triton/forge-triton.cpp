// forge-triton: prints a Python module of Triton kernels for the tiled forge IR of docs/tiling-design.md.
//
//   forge-opt model.mlir --forge-fuse --forge-tile | forge-triton -
//
// Every forge.linear and forge.matmul that carries a forge.tile gets a @triton.jit kernel of its own,
// specialised to its static shapes and tile (T47), and a function `run` that launches it. Each
// function of the module becomes a Python function with the same name that runs its ops in
// order: the other forge ops (transpose, add, relu, reshape) become torch calls, a forge.const
// becomes a parameter (after the function's own arguments), so the weights are the caller's.
//
// What the specialisation does, all decided here and not in the kernel:
// - the tile [Tm, Tn, Tk] is the pass's; a side smaller than 16 is raised to 16, the smallest block
//   tl.dot is documented to take (the Triton 3.7 build used to test this compiles smaller ones, an older
//   one may not; the masks cover the extra rows). The grid is ceil(M / BM) x ceil(N / BN).
// - a mask is emitted only for an axis the block does not divide (the ragged edge of decision D4);
// - the K loop is emitted only if there is more than one step; the bias and the relu come after it
//   (decision D5: relu of a partial sum would be wrong);
// - f32 uses IEEE precision in tl.dot (TF32 is Triton's default on Ampere and newer, and would not
//   match torch), f16 and bf16 take the default; the accumulator is f32 in every case.
// The operands are read through their strides, so a transposed weight is not copied. Leading dimensions
// of a rank > 2 input fold into M.
//
// Not covered: conv2d, im2col and the int8 ops (an error), dynamic shapes, any op without a tile.

#include "Forge/ForgeDialect.h"
#include "Forge/ForgeOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include "log/forge_log.h"

using namespace mlir;
namespace cl = llvm::cl;
using llvm::raw_ostream;

static cl::opt<std::string> inputFile(cl::Positional, cl::desc("<tiled forge IR, or - for stdin>"),
                                      cl::init("-"));

namespace {

struct Dtype {
  const char *tl, *torch;
  bool ieee; // f32: tl.dot must not use TF32
};

LogicalResult dtypeOf(Type t, Dtype &d) {
  if (t.isF32())
    d = {"tl.float32", "torch.float32", true};
  else if (t.isF16())
    d = {"tl.float16", "torch.float16", false};
  else if (t.isBF16())
    d = {"tl.bfloat16", "torch.bfloat16", false};
  else
    return failure();
  return success();
}

int64_t ceilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

std::string join(const std::vector<std::string> &v, const char *sep) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i)
    s += (i ? sep : "") + v[i];
  return s;
}

std::string shapeTuple(ArrayRef<int64_t> shape) {
  std::string s = "(";
  for (int64_t d : shape)
    s += std::to_string(d) + ", ";
  return s + ")";
}

// "a and b" of the masks an axis needs, or "" for none
std::string both(const std::string &a, const std::string &b) {
  return a.empty() ? b : b.empty() ? a : a + " & " + b;
}

struct Gemm {
  Operation *op;
  std::string name;
  bool hasBias, relu;
  int64_t m, n, k;                  // M folds the leading dimensions of the input
  int64_t bm, bn, bk;               // the blocks the kernel uses
  Dtype dt;
  RankedTensorType in, out;
};

// the kernel and its launcher
void emitGemm(raw_ostream &os, const Gemm &g) {
  const bool maskM = g.m % g.bm, maskN = g.n % g.bn, maskK = g.k % g.bk;
  const int64_t steps = ceilDiv(g.k, g.bk);
  const std::string kk = steps > 1 ? "(k + rk)" : "rk";
  auto aMask = both(maskM ? "(rm < " + std::to_string(g.m) + ")[:, None]" : "",
                    maskK ? "(" + kk + " < " + std::to_string(g.k) + ")[None, :]" : "");
  auto bMask = both(maskK ? "(" + kk + " < " + std::to_string(g.k) + ")[:, None]" : "",
                    maskN ? "(rn < " + std::to_string(g.n) + ")[None, :]" : "");
  auto yMask = both(maskM ? "(rm < " + std::to_string(g.m) + ")[:, None]" : "",
                    maskN ? "(rn < " + std::to_string(g.n) + ")[None, :]" : "");
  auto load = [&](const char *ptrs, const std::string &mask) {
    return std::string("tl.load(") + ptrs + (mask.empty() ? "" : ", mask=" + mask + ", other=0.0") + ")";
  };

  os << "\n\n@triton.jit\ndef " << g.name << "(x_ptr, w_ptr, b_ptr, y_ptr, sxm, sxk, swk, swn, sb):\n";
  os << "    pid_m = tl.program_id(0)\n    pid_n = tl.program_id(1)\n";
  os << "    rm = pid_m * " << g.bm << " + tl.arange(0, " << g.bm << ")\n";
  os << "    rn = pid_n * " << g.bn << " + tl.arange(0, " << g.bn << ")\n";
  os << "    rk = tl.arange(0, " << g.bk << ")\n";
  os << "    acc = tl.zeros((" << g.bm << ", " << g.bn << "), dtype=tl.float32)\n";
  std::string ind = "    ";
  if (steps > 1) {
    os << "    for k in range(0, " << g.k << ", " << g.bk << "):\n";
    ind = "        ";
  }
  os << ind << "a = " << load(("x_ptr + rm[:, None] * sxm + " + kk + "[None, :] * sxk").c_str(), aMask) << "\n";
  os << ind << "b = " << load(("w_ptr + " + kk + "[:, None] * swk + rn[None, :] * swn").c_str(), bMask) << "\n";
  os << ind << "acc = tl.dot(a, b, acc" << (g.dt.ieee ? ", input_precision=\"ieee\"" : "") << ")\n";
  if (g.hasBias) {
    os << "    bias = " << load("b_ptr + rn * sb", maskN ? "rn < " + std::to_string(g.n) : "") << "\n";
    os << "    acc = acc + bias[None, :].to(tl.float32)\n";
  }
  if (g.relu)
    os << "    acc = tl.maximum(acc, 0.0)\n";
  os << "    tl.store(y_ptr + rm[:, None] * " << g.n << " + rn[None, :], acc.to(" << g.dt.tl << ")"
     << (yMask.empty() ? "" : ", mask=" + yMask) << ")\n";

  const bool fold = g.in.getRank() > 2;
  os << "\n\ndef " << g.name << "_run(x, w" << (g.hasBias ? ", b" : "") << "):\n";
  if (fold)
    os << "    x = x.reshape(" << g.m << ", " << g.k << ")  # leading dimensions fold into M\n";
  os << "    y = torch.empty((" << g.m << ", " << g.n << "), dtype=" << g.dt.torch << ", device=x.device)\n";
  os << "    " << g.name << "[(" << ceilDiv(g.m, g.bm) << ", " << ceilDiv(g.n, g.bn)
     << ")](x, w, " << (g.hasBias ? "b" : "None") << ", y, x.stride(0), x.stride(1), w.stride(0), w.stride(1), "
     << (g.hasBias ? "b.stride(0)" : "0") << ")\n";
  os << "    return " << (fold ? "y.reshape(" + shapeTuple(g.out.getShape()) + ")" : "y") << "\n";
}

LogicalResult emitFunction(raw_ostream &os, func::FuncOp fn, int &kernels) {
  std::string kernelText, body;
  llvm::raw_string_ostream ks(kernelText), bs(body);
  llvm::DenseMap<Value, std::string> names;
  std::vector<std::string> params, constParams;
  for (auto arg : fn.getArguments()) {
    names[arg] = "arg" + std::to_string(arg.getArgNumber());
    params.push_back(names[arg]);
  }
  int next = 0;
  auto nameOf = [&](Value v) { return names[v]; };
  for (Operation &op : fn.getBody().front()) {
    if (auto c = dyn_cast<forge::ConstOp>(op)) {
      names[c.getResult()] = "c" + std::to_string(constParams.size());
      constParams.push_back(names[c.getResult()]);
    } else if (auto t = dyn_cast<forge::TransposeOp>(op)) {
      names[t.getResult()] = "v" + std::to_string(next++);
      bs << "    " << names[t.getResult()] << " = torch.transpose(" << nameOf(t.getInput()) << ", 0, 1)\n";
    } else if (auto a = dyn_cast<forge::AddOp>(op)) {
      names[a.getResult()] = "v" + std::to_string(next++);
      bs << "    " << names[a.getResult()] << " = " << nameOf(a.getLhs()) << " + " << nameOf(a.getRhs()) << "\n";
    } else if (auto r = dyn_cast<forge::ReluOp>(op)) {
      names[r.getResult()] = "v" + std::to_string(next++);
      bs << "    " << names[r.getResult()] << " = torch.relu(" << nameOf(r.getInput()) << ")\n";
    } else if (auto r = dyn_cast<forge::ReshapeOp>(op)) {
      names[r.getResult()] = "v" + std::to_string(next++);
      bs << "    " << names[r.getResult()] << " = torch.reshape(" << nameOf(r.getInput()) << ", "
         << shapeTuple(cast<RankedTensorType>(r.getResult().getType()).getShape()) << ")\n";
    } else if (isa<forge::LinearOp, forge::MatmulOp>(op)) {
      auto tile = op.getAttrOfType<DenseI64ArrayAttr>("forge.tile");
      if (!tile)
        return op.emitError("forge-triton: no forge.tile on this op; run --forge-tile first");
      Gemm g;
      g.op = &op;
      g.in = cast<RankedTensorType>(op.getOperand(0).getType());
      g.out = cast<RankedTensorType>(op.getResult(0).getType());
      auto w = cast<RankedTensorType>(op.getOperand(1).getType());
      if (failed(dtypeOf(g.in.getElementType(), g.dt)))
        return op.emitError("forge-triton: element type ") << g.in.getElementType() << " is not f32, f16 or bf16";
      if (!g.in.hasStaticShape() || !w.hasStaticShape())
        return op.emitError("forge-triton: dynamic shapes are not supported");
      g.k = w.getDimSize(0);
      g.n = w.getDimSize(1);
      g.m = g.in.getNumElements() / g.k;
      ArrayRef<int64_t> t3 = tile.asArrayRef();
      if (t3.size() != 3)
        return op.emitError("forge-triton: forge.tile must have three entries");
      for (int64_t t : t3)
        if (t < 1 || (t & (t - 1)))
          return op.emitError("forge-triton: tile sizes must be powers of two, got ") << t;
      g.bm = std::max<int64_t>(t3[0], 16);
      g.bn = std::max<int64_t>(t3[1], 16);
      g.bk = std::max<int64_t>(t3[2], 16);
      g.hasBias = isa<forge::LinearOp>(op);
      g.relu = g.hasBias && cast<forge::LinearOp>(op).getRelu();
      g.name = std::string(g.hasBias ? "forge_linear_" : "forge_matmul_") + std::to_string(kernels++);
      emitGemm(ks, g);
      names[op.getResult(0)] = "v" + std::to_string(next++);
      bs << "    " << names[op.getResult(0)] << " = " << g.name << "_run(";
      for (unsigned i = 0; i < op.getNumOperands(); ++i)
        bs << (i ? ", " : "") << nameOf(op.getOperand(i));
      bs << ")\n";
    } else if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      std::vector<std::string> rs;
      for (Value v : ret.getOperands())
        rs.push_back(nameOf(v));
      bs << "    return " << join(rs, ", ") << "\n";
    } else {
      return op.emitError("forge-triton: ") << op.getName().getStringRef() << " is not supported";
    }
  }
  os << kernelText;
  for (auto &c : constParams)
    params.push_back(c);
  os << "\n\ndef " << fn.getName() << "(" << join(params, ", ") << "):\n";
  if (!constParams.empty())
    os << "    # the arguments after the inputs are the function's forge.const values, in order\n";
  os << body;
  return success();
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "forge-triton: Triton source from tiled forge IR\n");
  FORGE_LOG(Info, "forge-triton") << "start argv=" << forge_log::args(argc, argv);
  MLIRContext ctx;
  ctx.loadDialect<forge::ForgeDialect, func::FuncDialect>();
  OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(inputFile, &ctx);
  if (!module) {
    FORGE_LOG(Error, "forge-triton") << "cannot parse " << inputFile;
    return 1;
  }
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "# generated by forge-triton from " << inputFile << ": do not edit\n"
     << "import torch\nimport triton\nimport triton.language as tl\n";
  int kernels = 0;
  for (auto fn : module->getOps<func::FuncOp>())
    if (failed(emitFunction(os, fn, kernels))) {
      FORGE_LOG(Error, "forge-triton") << "@" << fn.getName().str() << " cannot be generated (the diagnostic above says why)";
      return 1; // nothing is printed: the output of a failed run must not look like a module
    }
  llvm::outs() << text;
  FORGE_LOG(Info, "forge-triton") << "done kernels=" << kernels << " bytes=" << text.size();
  return 0;
}
