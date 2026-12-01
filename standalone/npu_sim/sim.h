// The simulated NPU of docs/npu-design.md: what each op costs and how the three engines overlap
// (the scoreboard of decision D2), and the arithmetic of each op. This is python/tests/
// npu_reference.py in C++, and the reference is what the tests hold it to, cycle for cycle.
//
// Nothing here knows about MLIR: an op is an engine, a cost, and the byte ranges it reads and
// writes. tools/forge-npu-sim builds them from an npu program.
#ifndef NPUSIM_SIM_H
#define NPUSIM_SIM_H

#include <cstdint>
#include <string>
#include <vector>

namespace npusim {

constexpr int64_t kF32 = 4; // bytes per element; v1 is f32 only

// Every number of the machine, the defaults of NpuConfig in npu_reference.py (a test compares).
struct Config {
  int64_t sram_bytes = 3 * 1024 * 1024;
  int64_t align = 64;
  int64_t dma_setup = 100;   // cycles of latency per DMA descriptor
  int64_t burst_bytes = 64;  // DDR is read and written in bursts of this size
  int64_t burst_cycles = 2;  // 64 B / 2 cycles = 32 bytes per cycle
  int64_t mxu_rows = 32;     // the matrix unit is mxu_rows x mxu_cols multiply-adds
  int64_t mxu_cols = 32;
  int64_t mxu_drain = 32;    // cycles after the last k step until the result is in SRAM
  int64_t mxu_int8_k = 2;    // k steps an int8 matmul takes in one cycle (T81): the array does 2x the MACs
  int64_t vpu_lanes = 64;
  int64_t vpu_latency = 8;
};

// Host is not part of the NPU: the CPU that builds an im2col matrix between DMAs (T79). Its ops
// take no time; they wait for the DMA that wrote what they read, and DMA waits for what they write.
enum Engine { Dma = 0, Mxu = 1, Vpu = 2, Host = 3 };
const char *engine_name(Engine e);

// Bytes [lo, hi) of the SRAM or of DDR.
struct Range {
  bool sram;
  int64_t lo, hi;
};

struct Op {
  Engine engine;
  std::string name;
  int64_t cycles = 0;
  std::vector<Range> reads, writes;
  int64_t dma_bytes = 0;       // bytes the transfer is for
  int64_t dma_burst_bytes = 0; // bytes it occupies on the DDR bus, in whole bursts
  int64_t macs = 0;            // useful multiply-adds
  bool int8 = false;           // an int8 matmul: its macs run at mxu_int8_k times the f32 rate
  int64_t padded_macs = 0;     // what the array did, padded to whole blocks
  int64_t host_bytes = 0;      // bytes a host op wrote to DDR (counted apart from DMA bytes)
};

int64_t dma_cycles(const Config &, int64_t rows, int64_t row_bytes);
int64_t mxu_cycles(const Config &, int64_t m, int64_t n, int64_t k, bool int8 = false);
int64_t vpu_cycles(const Config &, int64_t elements);

// DDR -> SRAM (load) and SRAM -> DDR (store): `rows` rows of `row_bytes`, `stride` bytes apart in
// DDR and packed in SRAM.
Op make_load(const Config &, int64_t ddr, int64_t sram, int64_t rows, int64_t row_bytes,
             int64_t stride);
Op make_store(const Config &, int64_t ddr, int64_t sram, int64_t rows, int64_t row_bytes,
              int64_t stride);
// c[m,n] (+)= a[m,k] b[k,n], the buffers packed row-major at those SRAM byte offsets.
// With `int8` the operands a and b are i8 (one byte an element) and c an i32 accumulator.
Op make_matmul(const Config &, int64_t a, int64_t b, int64_t c, int64_t m, int64_t n, int64_t k,
               bool accumulate, bool int8 = false);
// A vector-unit op over `elements` values that reads and writes the given SRAM ranges (the
// dequantize and quantize of T81, which change element type, so are not in place).
Op make_vpu(const Config &, const std::string &name, int64_t elements, std::vector<Range> reads,
            std::vector<Range> writes);
// A host op: reads all of DDR bytes [src_lo, src_hi) and writes all of [dst_lo, dst_hi).
Op make_host(const std::string &name, int64_t src_lo, int64_t src_hi, int64_t dst_lo,
             int64_t dst_hi);
// In place over `elements` f32 values at `buf`; a bias add also reads `operand_bytes` at `operand`.
Op make_eltwise(const Config &, const std::string &name, int64_t buf, int64_t elements,
                int64_t operand = -1, int64_t operand_bytes = 0);

// The verifier of T68 on a whole program: every SRAM range inside the SRAM and aligned, none
// empty. Returns false with a message, else the SRAM high-water mark in `peak`.
bool check_program(const Config &, const std::vector<Op> &, int64_t &peak, std::string &error);

struct Report {
  int64_t cycles = 0;
  std::vector<int64_t> start, end;
  int64_t busy[4] = {0, 0, 0, 0};
  int64_t dma_bytes = 0, dma_burst_bytes = 0, macs = 0, padded_macs = 0, host_bytes = 0;
  int64_t int8_macs = 0; // of macs, the ones of int8 matmuls
  int64_t sram_peak = 0;
  // Useful multiply-adds over what the array could have done in the whole run: 1024 an f32
  // cycle, and mxu_int8_k times that when the matmul is int8.
  double mxu_utilisation(const Config &) const;
};

// Each engine runs its ops in program order. An op starts when its engine is free and every
// earlier op that conflicts with it (read after write, write after read, write after write) has
// finished. So the schedule can change the time a program takes but never its result.
// The program must have passed check_program.
Report run(const Config &, const std::vector<Op> &);

// The arithmetic, on row-major f32 matrices. c is written only after the product is formed, so a
// buffer that overlaps an input still gives the product of the inputs as they were.
void exec_matmul(const float *a, const float *b, float *c, int64_t m, int64_t n, int64_t k,
                 bool accumulate);

} // namespace npusim

#endif // NPUSIM_SIM_H
