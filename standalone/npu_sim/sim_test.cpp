#include <cstdio>
#include <string>

#include "sim.h"

using namespace npusim;

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

// The worked example of docs/npu-design.md: C[64,64] = A[64,128] B[128,64], tile 64 x 64 x 64,
// with `buffers` slots for the slices (the layout of npu_reference.layout).
static std::vector<Op> worked(const Config &c, int buffers) {
  const int64_t slice = 64 * 64 * kF32, K = 128, N = 64;
  const int64_t b_ddr = 64 * K * kF32, c_ddr = b_ddr + K * N * kF32;
  auto a_at = [&](int s) { return s * slice; };
  auto b_at = [&](int s) { return buffers * slice + s * slice; };
  int64_t acc = 2 * buffers * slice;
  std::vector<Op> ops;
  for (int step = 0; step < 2; ++step) {
    int s = step % buffers;
    int64_t k0 = step * 64;
    ops.push_back(make_load(c, k0 * kF32, a_at(s), 64, 64 * kF32, K * kF32));
    ops.push_back(make_load(c, b_ddr + k0 * N * kF32, b_at(s), 64, 64 * kF32, N * kF32));
    ops.push_back(make_matmul(c, a_at(s), b_at(s), acc, 64, 64, 64, step > 0));
  }
  ops.push_back(make_store(c, c_ddr, acc, 64, 64 * kF32, N * kF32));
  return ops;
}

static Report timed(const Config &c, const std::vector<Op> &ops, int64_t *peak = nullptr) {
  int64_t p;
  std::string e;
  CHECK(check_program(c, ops, p, e));
  if (peak)
    *peak = p;
  return run(c, ops);
}

int main() {
  Config c;

  // What one op costs.
  CHECK(dma_cycles(c, 64, 256) == 100 + 64 * 4 * 2);
  CHECK(dma_cycles(c, 1, 1) == 102);
  CHECK(mxu_cycles(c, 64, 64, 64) == 2 * 2 * 64 + 32);
  CHECK(mxu_cycles(c, 1, 1, 1) == 33);
  CHECK(vpu_cycles(c, 1) == 9);
  CHECK(vpu_cycles(c, 4096) == 72);
  Op odd = make_load(c, 0, 0, 3, 100, 400);
  CHECK(odd.dma_bytes == 300 && odd.dma_burst_bytes == 3 * 128);
  Op mm = make_matmul(c, 0, 4096, 8192, 33, 1, 5, false);
  CHECK(mm.macs == 33 * 5 && mm.padded_macs == 64 * 32 * 5);

  // The worked example: one buffer 3,636 cycles in 49,152 bytes, two buffers 3,348 in 81,920.
  int64_t peak;
  Report one = timed(c, worked(c, 1), &peak);
  CHECK(one.cycles == 3636 && peak == 49152);
  Report two = timed(c, worked(c, 2), &peak);
  CHECK(two.cycles == 3348 && peak == 81920);
  CHECK(two.dma_bytes == one.dma_bytes && two.macs == 2 * 64 * 64 * 64);
  CHECK(two.busy[Mxu] == 2 * 288 && two.busy[Vpu] == 0);

  // The three hazards, and what is not one.
  {
    // read after write: the matmul waits for the load of its operand
    std::vector<Op> ops = {make_load(c, 0, 0, 1, 64, 64), make_matmul(c, 0, 4096, 8192, 4, 4, 4, false)};
    ops[1].reads = {{true, 0, 64}};
    Report r = timed(c, ops);
    CHECK(r.start[1] == r.end[0]);
    // write after read: the load into a buffer the matmul reads waits for the matmul
    std::vector<Op> war = {make_matmul(c, 0, 4096, 8192, 4, 4, 4, false), make_load(c, 0, 0, 1, 64, 64)};
    r = timed(c, war);
    CHECK(r.start[1] == r.end[0]);
    // write after write: two loads of the same bytes, on the same engine anyway; use a store and
    // a load of the same SRAM bytes (DDR different): load after the store's read of it is WAR
    std::vector<Op> waw = {make_matmul(c, 0, 4096, 8192, 4, 4, 4, false), make_matmul(c, 16384, 20480, 8192, 4, 4, 4, false)};
    r = timed(c, waw);
    CHECK(r.start[1] == r.end[0]);  // same engine, and both write the same C
    // no conflict, other engines: they overlap from cycle 0
    std::vector<Op> indep = {make_load(c, 0, 0, 1, 64, 64), make_eltwise(c, "relu", 65536, 16)};
    r = timed(c, indep);
    CHECK(r.start[0] == 0 && r.start[1] == 0);
    // one DMA channel: two independent loads run one after the other
    std::vector<Op> chan = {make_load(c, 0, 0, 1, 64, 64), make_load(c, 4096, 4096, 1, 64, 64)};
    r = timed(c, chan);
    CHECK(r.start[1] == r.end[0]);
    // two reads of the same bytes do not conflict
    std::vector<Op> rr = {make_matmul(c, 0, 4096, 8192, 4, 4, 4, false), make_eltwise(c, "relu", 0, 4)};
    rr[1].writes.clear();
    rr[1].engine = Vpu;
    r = timed(c, rr);
    CHECK(r.start[1] == 0);
  }

  // INT8 (T81): the array takes two k steps a cycle, the drain is the same, and the operands are
  // a byte an element while the accumulator stays four.
  CHECK(mxu_cycles(c, 64, 64, 64, true) == 2 * 2 * 32 + 32);
  CHECK(mxu_cycles(c, 64, 64, 65, true) == 2 * 2 * 33 + 32);
  CHECK(mxu_cycles(c, 1, 1, 1, true) == 1 + 32);
  {
    Op q = make_matmul(c, 0, 4096, 8192, 64, 64, 64, true, true);
    CHECK(q.int8 && q.macs == 64 * 64 * 64 && q.cycles == 2 * 2 * 32 + 32);
    CHECK(q.reads.size() == 3 && q.reads[0].hi - q.reads[0].lo == 64 * 64);   // i8 a
    CHECK(q.reads[1].hi - q.reads[1].lo == 64 * 64);                          // i8 b
    CHECK(q.reads[2].hi - q.reads[2].lo == 64 * 64 * 4);                      // i32 c, read to accumulate
    CHECK(q.writes[0].hi - q.writes[0].lo == 64 * 64 * 4);
    // 64^3 multiply-adds at 2048 a cycle is 128 cycles; the run takes 160 (the drain is 32)
    Report r = timed(c, {q});
    CHECK(r.int8_macs == q.macs && r.macs == q.macs);
    CHECK(r.mxu_utilisation(c) > 0.79 && r.mxu_utilisation(c) < 0.81);  // 64^3 / 2048 = 128 ideal cycles of 160
  }
  {
    Op v = make_vpu(c, "dequant", 4096, {{true, 0, 16384}, {true, 16384, 16640}}, {{true, 20480, 36864}});
    CHECK(v.engine == Vpu && v.cycles == 8 + 64 && v.name == "dequant");
  }

  // The verifier of a program.
  {
    std::string e;
    int64_t p;
    CHECK(!check_program(c, {make_eltwise(c, "relu", 32, 4)}, p, e) && e.find("not 64-aligned") != std::string::npos);
    CHECK(!check_program(c, {make_eltwise(c, "relu", c.sram_bytes - 64, 32)}, p, e) && e.find("but SRAM is") != std::string::npos);
    Op empty = make_eltwise(c, "relu", 0, 4);
    empty.reads[0].hi = 0;
    CHECK(!check_program(c, {empty}, p, e) && e.find("empty range") != std::string::npos);
    CHECK(check_program(c, {make_eltwise(c, "relu", c.sram_bytes - 64, 16)}, p, e) && p == c.sram_bytes);
  }

  // The arithmetic.
  {
    float a[] = {1, 2, 3, 4, 5, 6}, b[] = {1, 0, 0, 1, 1, 1}, out[4] = {10, 10, 10, 10};
    exec_matmul(a, b, out, 2, 2, 3, false);  // [[1,2,3],[4,5,6]] x [[1,0],[0,1],[1,1]]
    CHECK(out[0] == 4 && out[1] == 5 && out[2] == 10 && out[3] == 11);
    exec_matmul(a, b, out, 2, 2, 3, true);
    CHECK(out[0] == 8 && out[3] == 22);
    float x[] = {1, 2, 3, 4};  // c overlaps a: the product of the inputs as they were
    exec_matmul(x, x, x, 2, 2, 2, false);
    CHECK(x[0] == 7 && x[1] == 10 && x[2] == 15 && x[3] == 22);
  }

  std::printf(failures ? "%d failure(s)\n" : "all npu sim tests passed\n", failures);
  return failures ? 1 : 0;
}
