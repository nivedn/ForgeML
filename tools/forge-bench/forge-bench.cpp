// forge-bench: JIT-compiles a module in the LLVM dialect and times its `run` function.
//
//   forge-bench kernel.mlir [--opt=3] [--reps=7] [--min-time=0.05] [--lib=libX.dylib] [--check]
//                           [--memory]
//
// `run` is a function with no arguments that calls the kernel and hands the result to
// `forge_sink(memref<*xf32>)`, which this tool provides. The sink is what keeps the compiler from
// deleting the work: it cannot see what the sink does with the buffer. Only the calls of `run` are
// timed; reading the file, JIT compilation and warm-up are not.
//
// With --memory one more call is run with the heap tracked (the program's malloc, aligned_alloc and
// free are replaced by counting versions, for that call only), and the bytes it allocated, the
// peak number of bytes alive at once, and the bytes still alive at the end (leaked) are printed.
//
// Output: one JSON line with the minimum and median seconds per call. With --check the module is
// run once more and two sums of the result are printed (in double): the sum of its elements, and
// the sum of each element times its position (counting from 1, in row-major order). The second
// changes when the elements are permuted, which the first cannot see. The caller uses them to
// confirm that the code it timed computes the right numbers.

#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/TargetSelect.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "log/forge_log.h"
#include <unordered_map>
#include <vector>

using namespace llvm;

static cl::opt<std::string> inputFile(cl::Positional, cl::desc("<module in the LLVM dialect>"),
                                      cl::Required);
static cl::opt<std::string> entry("entry", cl::desc("function to time"), cl::init("run"));
static cl::opt<unsigned> optLevel("opt", cl::desc("LLVM optimization level (0-3)"), cl::init(3));
static cl::opt<unsigned> reps("reps", cl::desc("timed repetitions"), cl::init(7));
static cl::opt<double> minTime("min-time", cl::desc("seconds per repetition, at least"),
                               cl::init(0.05));
static cl::list<std::string> libs("lib", cl::desc("shared library to link"));
static cl::opt<std::string> noinline("noinline", cl::desc("function the optimizer must not inline"),
                                     cl::init("forge_main"));
static cl::opt<bool> dumpIR("dump-ir", cl::desc("print the optimized LLVM IR to stderr"));
static cl::opt<bool> memory("memory", cl::desc("also report the heap use of one call"));
static cl::opt<bool> check("check", cl::desc("also print the sum of the result"));

// The sum of the last result handed to the sink, when collecting.
static bool collecting = false;
static double collectedSum = 0, collectedWeighted = 0;

// An unranked memref arrives as (rank, pointer to its descriptor). The descriptor is
// {allocated, aligned, offset, sizes[rank], strides[rank]}.
extern "C" void forge_sink(int64_t rank, void *descriptor) {
  if (!collecting)
    return;
  auto *d = static_cast<int64_t *>(descriptor);
  auto *data = reinterpret_cast<float *>(d[1]) + d[2];
  const int64_t *sizes = d + 3, *strides = d + 3 + rank;
  std::vector<int64_t> index(rank, 0);
  double sum = 0, weighted = 0;
  int64_t position = 0;
  for (bool more = true; more;) {
    int64_t offset = 0;
    for (int64_t i = 0; i < rank; ++i)
      offset += index[i] * strides[i];
    sum += data[offset];
    weighted += double(++position) * data[offset];
    more = false;
    for (int64_t i = rank - 1; i >= 0 && !more; --i) {
      if (++index[i] < sizes[i])
        more = true;
      else
        index[i] = 0;
    }
  }
  collectedSum = sum;
  collectedWeighted = weighted;
}

// Heap tracking. The JIT'd program resolves malloc, aligned_alloc and free to these, which pass
// straight through unless `tracking` is set (so the timed calls pay one branch per allocation).
static bool tracking = false;
static std::unordered_map<void *, size_t> live;
static uint64_t allocatedBytes = 0, liveBytes = 0, peakBytes = 0, allocations = 0;

static void *track(void *p, size_t size) {
  if (tracking && p) {
    live[p] = size;
    allocatedBytes += size;
    liveBytes += size;
    peakBytes = std::max(peakBytes, liveBytes);
    ++allocations;
  }
  return p;
}
extern "C" void *forge_malloc(size_t size) { return track(malloc(size), size); }
extern "C" void *forge_aligned_alloc(size_t alignment, size_t size) {
  return track(aligned_alloc(alignment, size), size);
}
extern "C" void forge_free(void *p) {
  if (tracking && p) {
    auto it = live.find(p);
    if (it != live.end()) {
      liveBytes -= it->second;
      live.erase(it);
    }
  }
  free(p);
}

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int main(int argc, char **argv) {
  InitLLVM y(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "forge-bench\n");
  InitializeNativeTarget();
  InitializeNativeTargetAsmPrinter();
  FORGE_LOG(Info, "forge-bench") << "start argv=" << forge_log::args(argc, argv);

  mlir::DialectRegistry registry;
  registry.insert<mlir::LLVM::LLVMDialect>();
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(inputFile, &context);
  if (!module) {
    errs() << "forge-bench: cannot read " << inputFile << " as a module\n";
    FORGE_LOG(Error, "forge-bench") << "cannot read " << inputFile << " as a module";
    return 1;
  }

  // The kernel stays a call: inlined into `run`, the optimizer could specialize it to its one
  // constant input and time something other than what runs in a real program.
  auto optimize = mlir::makeOptimizingTransformer(optLevel, 0, nullptr);
  auto transformer = [&](Module *m) -> Error {
    if (Function *f = m->getFunction(noinline))
      f->addFnAttr(Attribute::NoInline);
    Error e = optimize(m);
    if (dumpIR)
      m->print(errs(), nullptr);
    return e;
  };
  mlir::ExecutionEngineOptions options;
  options.transformer = transformer;
  options.jitCodeGenOptLevel = optLevel == 0   ? CodeGenOptLevel::None
                               : optLevel == 1 ? CodeGenOptLevel::Less
                               : optLevel == 2 ? CodeGenOptLevel::Default
                                               : CodeGenOptLevel::Aggressive;
  std::vector<StringRef> libPaths(libs.begin(), libs.end());
  options.sharedLibPaths = libPaths;
  auto engine = mlir::ExecutionEngine::create(*module, options);
  if (!engine) {
    std::string why = toString(engine.takeError());
    errs() << "forge-bench: JIT failed: " << why << "\n";
    FORGE_LOG(Error, "forge-bench") << "JIT failed: " << why;
    return 1;
  }
  (*engine)->registerSymbols([](orc::MangleAndInterner mangle) {
    orc::SymbolMap symbols;
    auto add = [&](const char *name, auto *fn) {
      symbols[mangle(name)] = {orc::ExecutorAddr::fromPtr(fn), JITSymbolFlags::Exported};
    };
    add("forge_sink", &forge_sink);
    add("malloc", &forge_malloc);
    add("aligned_alloc", &forge_aligned_alloc);
    add("free", &forge_free);
    return symbols;
  });
  auto symbol = (*engine)->lookup(entry);
  if (!symbol) {
    errs() << "forge-bench: no function " << entry << ": " << toString(symbol.takeError())
           << "\n";
    return 1;
  }
  auto run = reinterpret_cast<void (*)()>(*symbol);

  double checksum = 0, weighted = 0;
  if (check) {
    collecting = true;
    run();
    collecting = false;
    checksum = collectedSum;
    weighted = collectedWeighted;
  }
  uint64_t heapAllocated = 0, heapPeak = 0, heapLeaked = 0, heapCalls = 0;
  if (memory) {
    live.clear();
    allocatedBytes = liveBytes = peakBytes = allocations = 0;
    tracking = true;
    run();
    tracking = false;
    heapAllocated = allocatedBytes;
    heapPeak = peakBytes;
    heapLeaked = liveBytes;
    heapCalls = allocations;
    live.clear();
  }
  for (int i = 0; i < 3; ++i) // warm-up: page in the code and the data
    run();

  // Calls per repetition, chosen so that one repetition lasts at least --min-time.
  double t0 = now();
  run();
  double single = std::max(now() - t0, 1e-9);
  uint64_t calls = std::max<uint64_t>(1, static_cast<uint64_t>(minTime / single) + 1);

  std::vector<double> perCall;
  for (unsigned r = 0; r < reps; ++r) {
    double start = now();
    for (uint64_t c = 0; c < calls; ++c)
      run();
    perCall.push_back((now() - start) / calls);
  }
  std::sort(perCall.begin(), perCall.end());
  const uint64_t trackedWhileTiming = allocations - heapCalls; // 0 unless tracking stayed on
  printf("{\"min_s\": %.9g, \"median_s\": %.9g, \"reps\": %u, \"calls_per_rep\": %llu", perCall.front(),
         perCall[perCall.size() / 2], reps.getValue(), (unsigned long long)calls);
  if (check)
    printf(", \"sum\": %.12g, \"weighted_sum\": %.12g", checksum, weighted);
  if (memory)
    printf(", \"allocations\": %llu, \"allocated_bytes\": %llu, \"peak_bytes\": %llu, "
           "\"leaked_bytes\": %llu, \"tracked_while_timing\": %llu",
           (unsigned long long)heapCalls, (unsigned long long)heapAllocated,
           (unsigned long long)heapPeak, (unsigned long long)heapLeaked,
           (unsigned long long)trackedWhileTiming);
  printf("}\n");
  return 0;
}
