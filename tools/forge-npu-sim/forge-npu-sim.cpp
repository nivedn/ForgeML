// forge-npu-sim: runs an npu program on the simulated NPU of docs/npu-design.md and reports what
// it cost.
//
//   forge-npu-sim program.mlir [--in a.bin ...] [--out-dir dir] [--entry main]
//
// The program is what --forge-npu-pipeline prints: one function on memrefs, every sram.alloc
// with an offset (the planner's). The first arguments are inputs, filled from the --in files in
// order (raw little-endian f32, row-major); the arguments after them are outputs, zero at the
// start, and written to dir/out<N>.bin if --out-dir is given. Constants are the program's
// memref.globals.
//
// The ops run in program order on real arithmetic, so the outputs are the numbers the program
// computes; the timing is the scoreboard of standalone/npu_sim/sim.h. One JSON object on stdout:
// the totals (cycles, per-engine busy cycles, DMA bytes, multiply-adds, SRAM high-water mark,
// matrix-unit utilisation) and, one line per op, its engine, start and end cycle, bytes, and the
// highest SRAM byte it touches.

#include "Npu/NpuConfig.h"
#include "Npu/NpuOps.h"
#include "log/forge_log.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "npu_sim/sim.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <list>
#include <vector>

using namespace mlir;
using llvm::cl::opt;
namespace cl = llvm::cl;
using llvm::errs;
using llvm::outs;
using llvm::raw_ostream;
using llvm::Twine;

static cl::opt<std::string> inputFile(cl::Positional, cl::desc("<npu program>"), cl::Required);
static cl::list<std::string> inputs("in", cl::desc("raw f32 file for the next input argument"));
static cl::opt<std::string> outDir("out-dir", cl::desc("directory for out<N>.bin"));
static cl::opt<std::string> entry("entry", cl::desc("function to run (default: the first)"));
static cl::opt<int> int8K("int8-k", cl::desc("k steps an int8 matmul takes a cycle (default 2, T81)"),
                          cl::init(2));

namespace {

// A matrix in the SRAM or in DDR. `esize` is the bytes of an element: 4 for f32 and i32, 1 for i8.
// `data` is the same memory as floats, for the f32 ops (and only they may read it so).
struct Buf {
  bool sram = false;
  int64_t base = 0; // byte offset in the SRAM, or address in DDR
  float *data = nullptr;
  int64_t rows = 0, cols = 0;
  int64_t esize = 4;
  uint8_t *raw() const { return reinterpret_cast<uint8_t *>(data); }
  int8_t *i8() const { return reinterpret_cast<int8_t *>(data); }
  int32_t *i32() const { return reinterpret_cast<int32_t *>(data); }
  int64_t bytes() const { return rows * cols * esize; }
};

int64_t elementSize(Type t) { return (t.getIntOrFloatBitWidth() + 7) / 8; }

int fail(const Twine &msg) {
  errs() << "forge-npu-sim: " << msg << "\n";
  FORGE_LOG(Error, "forge-npu-sim") << msg.str();
  return 1;
}

struct Machine {
  npusim::Config cfg;
  std::vector<float> sram = std::vector<float>(cfg.sram_bytes / npusim::kF32, 0.0f);
  std::list<std::vector<float>> ddrStore; // stable addresses
  int64_t ddrNext = 0;
  DenseMap<Value, Buf> bufs;
  DenseMap<Value, int64_t> consts;
  std::vector<npusim::Op> ops;
  std::vector<std::string> origins; // of each op in `ops`: the npu.origin it carries, or ""
  std::string error;

  Buf *newDdr(Value v, ArrayRef<int64_t> shape, int64_t esize = 4) {
    int64_t bytes = shape[0] * shape[1] * esize;
    ddrStore.emplace_back((bytes + 3) / 4, 0.0f); // floats, so the storage is 4-aligned
    Buf b{false, ddrNext, ddrStore.back().data(), shape[0], shape[1], esize};
    ddrNext += bytes;
    return &(bufs[v] = b);
  }

  bool constant(Value v, int64_t &out) {
    auto it = consts.find(v);
    if (it == consts.end()) {
      error = "an index is not a constant";
      return false;
    }
    out = it->second;
    return true;
  }

  bool fill(Operation *op, ModuleOp module, bool &handled) {
    handled = true;
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto i = dyn_cast<IntegerAttr>(c.getValue()))
        consts[c.getResult()] = i.getInt();
      return true;
    }
    if (auto g = dyn_cast<memref::GetGlobalOp>(op)) {
      auto global = module.lookupSymbol<memref::GlobalOp>(g.getName());
      auto init = global ? dyn_cast_or_null<DenseElementsAttr>(global.getInitialValueAttr())
                         : DenseElementsAttr();
      if (!init) {
        error = "a global has no dense initial value";
        return false;
      }
      Type et = g.getType().getElementType();
      Buf *b = newDdr(g.getResult(), g.getType().getShape(), elementSize(et));
      int64_t i = 0;
      if (et.isF32()) {
        for (APFloat v : init.getValues<APFloat>())
          b->data[i++] = v.convertToFloat();
      } else if (et.isInteger(8)) {
        for (APInt v : init.getValues<APInt>())
          b->i8()[i++] = static_cast<int8_t>(v.getSExtValue());
      } else if (et.isInteger(32)) {
        for (APInt v : init.getValues<APInt>())
          b->i32()[i++] = static_cast<int32_t>(v.getSExtValue());
      } else {
        error = "a global holds a type the simulator does not know";
        return false;
      }
      return true;
    }
    if (auto a = dyn_cast<memref::AllocOp>(op)) {
      newDdr(a.getResult(), a.getType().getShape(), elementSize(a.getType().getElementType()));
      return true;
    }
    if (auto a = dyn_cast<npu::SramAllocOp>(op)) {
      if (!a.getOffset()) {
        error = "an sram.alloc has no offset: run --npu-plan-sram first";
        return false;
      }
      auto t = cast<MemRefType>(a.getBuffer().getType());
      int64_t off = *a.getOffset();
      bufs[a.getBuffer()] = {true, off, sram.data() + off / npusim::kF32, t.getDimSize(0),
                             t.getDimSize(1), elementSize(t.getElementType())};
      return true;
    }
    if (auto l = dyn_cast<npu::DmaLoadOp>(op)) {
      Buf &src = bufs[l.getSource()], &dst = bufs[l.getDestination()];
      int64_t i, j;
      if (!constant(l.getRow(), i) || !constant(l.getCol(), j))
        return false;
      int64_t es = dst.esize;
      for (int64_t r = 0; r < dst.rows; ++r)
        std::memcpy(dst.raw() + r * dst.cols * es, src.raw() + ((i + r) * src.cols + j) * es,
                    dst.cols * es);
      ops.push_back(npusim::make_load(cfg, src.base + (i * src.cols + j) * es, dst.base, dst.rows,
                                      dst.cols * es, src.cols * es));
      return true;
    }
    if (auto s = dyn_cast<npu::DmaStoreOp>(op)) {
      Buf &src = bufs[s.getSource()], &dst = bufs[s.getDestination()];
      int64_t i, j;
      if (!constant(s.getRow(), i) || !constant(s.getCol(), j))
        return false;
      int64_t es = src.esize;
      for (int64_t r = 0; r < src.rows; ++r)
        std::memcpy(dst.raw() + ((i + r) * dst.cols + j) * es, src.raw() + r * src.cols * es,
                    src.cols * es);
      ops.push_back(npusim::make_store(cfg, dst.base + (i * dst.cols + j) * es, src.base, src.rows,
                                       src.cols * es, dst.cols * es));
      return true;
    }
    if (auto m = dyn_cast<npu::MatmulTileOp>(op)) {
      Buf &a = bufs[m.getLhs()], &b = bufs[m.getRhs()], &c = bufs[m.getOutput()];
      bool acc = m.getAccumulate();
      bool int8 = a.esize == 1;
      if (int8) {
        // i8 x i8 summed exactly in i32; the product is formed before c is written, as in f32
        std::vector<int32_t> prod(static_cast<size_t>(a.rows * b.cols), 0);
        for (int64_t i = 0; i < a.rows; ++i)
          for (int64_t p = 0; p < a.cols; ++p) {
            int32_t x = a.i8()[i * a.cols + p];
            for (int64_t j = 0; j < b.cols; ++j)
              prod[i * b.cols + j] += x * static_cast<int32_t>(b.i8()[p * b.cols + j]);
          }
        for (size_t i = 0; i < prod.size(); ++i)
          c.i32()[i] = acc ? static_cast<int32_t>(static_cast<uint32_t>(c.i32()[i]) + static_cast<uint32_t>(prod[i])) : prod[i];
      } else {
        npusim::exec_matmul(a.data, b.data, c.data, a.rows, b.cols, a.cols, acc);
      }
      ops.push_back(
          npusim::make_matmul(cfg, a.base, b.base, c.base, a.rows, b.cols, a.cols, acc, int8));
      return true;
    }
    if (auto e = dyn_cast<npu::EltwiseOp>(op)) {
      Buf &buf = bufs[e.getBuffer()];
      int64_t n = buf.rows * buf.cols;
      if (e.getKind() == npu::EltwiseKind::Relu) {
        for (int64_t i = 0; i < n; ++i)
          buf.data[i] = std::max(buf.data[i], 0.0f);
        ops.push_back(npusim::make_eltwise(cfg, "relu", buf.base, n));
      } else {
        Buf &bias = bufs[e.getOperand()];
        int64_t values = bias.rows * bias.cols;
        for (int64_t r = 0; r < buf.rows; ++r)
          for (int64_t c = 0; c < buf.cols; ++c)
            buf.data[r * buf.cols + c] += bias.data[c];
        ops.push_back(npusim::make_eltwise(cfg, "bias", buf.base, n, bias.base,
                                           values * npusim::kF32));
      }
      return true;
    }
    if (auto d = dyn_cast<npu::DequantizeOp>(op)) {
      Buf &in = bufs[d.getInput()], &scale = bufs[d.getScale()], &out = bufs[d.getOutput()];
      for (int64_t r = 0; r < in.rows; ++r)
        for (int64_t c = 0; c < in.cols; ++c)
          out.data[r * in.cols + c] = static_cast<float>(in.i32()[r * in.cols + c]) * scale.data[c];
      int64_t n = in.rows * in.cols;
      ops.push_back(npusim::make_vpu(cfg, "dequant", n, {{true, in.base, in.base + in.bytes()},
                                                         {true, scale.base, scale.base + scale.bytes()}},
                                     {{true, out.base, out.base + out.bytes()}}));
      return true;
    }
    if (auto qz = dyn_cast<npu::QuantizeOp>(op)) {
      Buf &in = bufs[qz.getInput()], &out = bufs[qz.getOutput()];
      float scale = qz.getScale().convertToFloat();
      for (int64_t i = 0; i < in.rows * in.cols; ++i) {
        // the same operations, in float, as python/src/forge_importer/quantize.quantize_np
        float v = in.data[i] / scale;
        v = std::fmax(std::fmin(v, 127.0f), -127.0f);
        out.i8()[i] = static_cast<int8_t>(std::nearbyintf(v));
      }
      int64_t n = in.rows * in.cols;
      ops.push_back(npusim::make_vpu(cfg, "quant", n, {{true, in.base, in.base + in.bytes()}},
                                     {{true, out.base, out.base + out.bytes()}}));
      return true;
    }
    if (auto h = dyn_cast<npu::HostIm2ColOp>(op)) {
      Buf &src = bufs[h.getSource()], &dst = bufs[h.getResult()];
      ArrayRef<int64_t> image = h.getImage(), k = h.getKernel(), s = h.getStrides(),
                        p = h.getPadding();
      int64_t c = image[0], ih = image[1], iw = image[2];
      int64_t oh = (ih + 2 * p[0] - k[0]) / s[0] + 1, ow = (iw + 2 * p[1] - k[1]) / s[1] + 1;
      bool nchw = h.getLayout() == "nchw";
      for (int64_t y = 0; y < oh; ++y)
        for (int64_t x = 0; x < ow; ++x)
          for (int64_t ch = 0; ch < c; ++ch)
            for (int64_t kh = 0; kh < k[0]; ++kh)
              for (int64_t kw = 0; kw < k[1]; ++kw) {
                int64_t sy = y * s[0] + kh - p[0], sx = x * s[1] + kw - p[1];
                float v = 0.0f; // outside the image reads as zero
                if (sy >= 0 && sy < ih && sx >= 0 && sx < iw)
                  v = nchw ? src.data[(ch * ih + sy) * src.cols + sx]
                           : src.data[(sy * iw + sx) * src.cols + ch];
                dst.data[(y * ow + x) * dst.cols + (ch * k[0] + kh) * k[1] + kw] = v;
              }
      ops.push_back(npusim::make_host("im2col", src.base, src.base + src.rows * src.cols * npusim::kF32,
                                      dst.base, dst.base + dst.rows * dst.cols * npusim::kF32));
      return true;
    }
    if (auto h = dyn_cast<npu::HostToNchwOp>(op)) {
      Buf &src = bufs[h.getSource()], &dst = bufs[h.getResult()];
      int64_t c = h.getImage()[0], ih = h.getImage()[1], iw = h.getImage()[2];
      for (int64_t ch = 0; ch < c; ++ch)
        for (int64_t y = 0; y < ih; ++y)
          for (int64_t x = 0; x < iw; ++x)
            dst.data[(ch * ih + y) * dst.cols + x] = src.data[(y * iw + x) * src.cols + ch];
      ops.push_back(npusim::make_host("to_nchw", src.base, src.base + src.rows * src.cols * npusim::kF32,
                                      dst.base, dst.base + dst.rows * dst.cols * npusim::kF32));
      return true;
    }
    handled = isa<func::ReturnOp>(op);
    if (!handled)
      error = ("does not know " + op->getName().getStringRef()).str();
    return handled;
  }
};

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "run an npu program on the simulated NPU\n");
  FORGE_LOG(Info, "forge-npu-sim") << "start argv=" << forge_log::args(argc, argv);

  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect, memref::MemRefDialect, npu::NpuDialect>();
  OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(inputFile, &ctx);
  if (!module) {
    FORGE_LOG(Error, "forge-npu-sim") << "cannot parse " << inputFile << " (the diagnostic above says where)";
    return 1;
  }
  func::FuncOp fn;
  for (func::FuncOp f : module->getOps<func::FuncOp>())
    if (entry.empty() ? !fn : f.getName() == entry)
      fn = f;
  if (!fn || fn.getBody().empty())
    return fail("no function to run");

  Machine m;
  if (int8K < 1)
    return fail("--int8-k must be at least 1");
  m.cfg.mxu_int8_k = int8K;
  Block &body = fn.getBody().front();
  std::vector<Value> args; // by value: a pointer into the map would not survive its growth
  for (BlockArgument arg : body.getArguments()) {
    auto t = dyn_cast<MemRefType>(arg.getType());
    if (!t || t.getRank() != 2 || !t.getElementType().isF32() || t.getMemorySpace())
      return fail("every argument must be a rank 2 f32 memref in DDR");
    m.newDdr(arg, t.getShape());
    args.push_back(arg);
  }
  if (inputs.size() > args.size())
    return fail("more --in files than arguments");
  for (size_t i = 0; i < inputs.size(); ++i) {
    std::ifstream in(inputs[i], std::ios::binary);
    Buf &dst = m.bufs[args[i]];
    size_t bytes = dst.rows * dst.cols * sizeof(float);
    in.read(reinterpret_cast<char *>(dst.data), bytes);
    if (!in || in.peek() != EOF)
      return fail(inputs[i] + " does not hold exactly " + Twine(bytes) + " bytes");
  }

  for (Operation &op : body) {
    bool handled;
    size_t before = m.ops.size();
    if (!m.fill(&op, *module, handled)) {
      op.emitError(m.error);
      return 1;
    }
    if (m.ops.size() > before) {
      auto origin = op.getAttrOfType<StringAttr>(npu::kOriginAttr);
      m.origins.push_back(origin ? origin.getValue().str() : "");
    }
  }
  int64_t peak;
  std::string error;
  if (!npusim::check_program(m.cfg, m.ops, peak, error))
    return fail(error);
  npusim::Report r = npusim::run(m.cfg, m.ops);
  r.sram_peak = peak;

  if (!outDir.empty())
    for (size_t i = inputs.size(); i < args.size(); ++i) {
      std::ofstream out(outDir + "/out" + std::to_string(i - inputs.size()) + ".bin",
                        std::ios::binary);
      const Buf &src = m.bufs[args[i]];
      out.write(reinterpret_cast<const char *>(src.data), src.rows * src.cols * sizeof(float));
    }

  raw_ostream &o = outs();
  o << "{\"cycles\": " << r.cycles << ", \"busy\": {\"dma\": " << r.busy[0]
    << ", \"mxu\": " << r.busy[1] << ", \"vpu\": " << r.busy[2] << ", \"host\": " << r.busy[3] << "}, \"dma_bytes\": "
    << r.dma_bytes << ", \"dma_burst_bytes\": " << r.dma_burst_bytes << ", \"macs\": " << r.macs
    << ", \"padded_macs\": " << r.padded_macs << ", \"int8_macs\": " << r.int8_macs
    << ", \"host_bytes\": " << r.host_bytes
    << ", \"sram_peak\": " << r.sram_peak
    << ", \"mxu_utilisation\": " << llvm::format("%.6f", r.mxu_utilisation(m.cfg)) << ",\n";

  // The counters summed per forge op, in the order the ops first appear. `span` is from its first
  // op's start to its last op's end; spans overlap when the next op's loads are issued early.
  struct Sum {
    std::string origin;
    int64_t ops = 0, busy[4] = {0, 0, 0, 0}, dma_bytes = 0, burst = 0, macs = 0, padded = 0, host = 0;
    int64_t start = INT64_MAX, end = 0, sram_hi = 0;
  };
  std::vector<Sum> sums;
  for (size_t i = 0; i < m.ops.size(); ++i) {
    const npusim::Op &op = m.ops[i];
    Sum *s = nullptr;
    for (Sum &c : sums)
      if (c.origin == m.origins[i])
        s = &c;
    if (!s) {
      sums.push_back({});
      s = &sums.back();
      s->origin = m.origins[i];
    }
    ++s->ops;
    s->busy[op.engine] += op.cycles;
    s->dma_bytes += op.dma_bytes;
    s->burst += op.dma_burst_bytes;
    s->macs += op.macs;
    s->padded += op.padded_macs;
    s->host += op.host_bytes;
    s->start = std::min(s->start, r.start[i]);
    s->end = std::max(s->end, r.end[i]);
    for (const auto *list : {&op.reads, &op.writes})
      for (const npusim::Range &rg : *list)
        if (rg.sram)
          s->sram_hi = std::max(s->sram_hi, rg.hi);
  }
  o << " \"by_origin\": [\n";
  for (size_t i = 0; i < sums.size(); ++i) {
    const Sum &s = sums[i];
    o << "  {\"origin\": \"" << s.origin << "\", \"ops\": " << s.ops << ", \"busy\": {\"dma\": "
      << s.busy[0] << ", \"mxu\": " << s.busy[1] << ", \"vpu\": " << s.busy[2]
      << ", \"host\": " << s.busy[3] << "}, \"dma_bytes\": " << s.dma_bytes << ", \"dma_burst_bytes\": " << s.burst
      << ", \"macs\": " << s.macs << ", \"padded_macs\": " << s.padded
      << ", \"host_bytes\": " << s.host
      << ", \"start\": " << s.start << ", \"end\": " << s.end << ", \"sram_hi\": " << s.sram_hi
      << "}" << (i + 1 < sums.size() ? "," : "") << "\n";
  }
  o << " ],\n \"ops\": [\n";
  for (size_t i = 0; i < m.ops.size(); ++i) {
    const npusim::Op &op = m.ops[i];
    int64_t hi = 0;
    for (const auto *list : {&op.reads, &op.writes})
      for (const npusim::Range &rg : *list)
        if (rg.sram)
          hi = std::max(hi, rg.hi);
    o << "  {\"op\": \"" << op.name << "\", \"engine\": \"" << npusim::engine_name(op.engine)
      << "\", \"origin\": \"" << m.origins[i] << "\", \"start\": " << r.start[i] << ", \"end\": " << r.end[i]
      << ", \"dma_bytes\": " << op.dma_bytes << ", \"macs\": " << op.macs
      << ", \"sram_hi\": " << hi << "}" << (i + 1 < m.ops.size() ? "," : "") << "\n";
  }
  o << " ]}\n";
  return 0;
}
