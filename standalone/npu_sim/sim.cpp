#include "sim.h"

#include <algorithm>
#include <utility>
#include "log/forge_log.h"

namespace npusim {

namespace {
int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

bool overlap(const Range &a, const Range &b) {
  return a.sram == b.sram && a.lo < b.hi && b.lo < a.hi;
}

// True when x and y touch common bytes and at least one of them writes.
bool conflict(const Op &x, const Op &y) {
  for (const Range &w : x.writes) {
    for (const Range &r : y.reads)
      if (overlap(w, r))
        return true;
    for (const Range &r : y.writes)
      if (overlap(w, r))
        return true;
  }
  for (const Range &r : x.reads)
    for (const Range &w : y.writes)
      if (overlap(r, w))
        return true;
  return false;
}
} // namespace

const char *engine_name(Engine e) {
  switch (e) {
  case Dma: return "dma";
  case Mxu: return "mxu";
  case Host: return "host";
  default: return "vpu";
  }
}

int64_t dma_cycles(const Config &c, int64_t rows, int64_t row_bytes) {
  return c.dma_setup + rows * ceil_div(row_bytes, c.burst_bytes) * c.burst_cycles;
}

int64_t mxu_cycles(const Config &c, int64_t m, int64_t n, int64_t k, bool int8) {
  int64_t steps = int8 ? ceil_div(k, c.mxu_int8_k) : k;
  return ceil_div(m, c.mxu_rows) * ceil_div(n, c.mxu_cols) * steps + c.mxu_drain;
}

int64_t vpu_cycles(const Config &c, int64_t elements) {
  return c.vpu_latency + ceil_div(elements, c.vpu_lanes);
}

static Op transfer(const Config &c, const char *name, bool is_load, int64_t ddr, int64_t sram,
                   int64_t rows, int64_t row_bytes, int64_t stride) {
  Op op{Dma, name};
  op.cycles = dma_cycles(c, rows, row_bytes);
  Range d{false, ddr, ddr + (rows - 1) * stride + row_bytes};
  Range s{true, sram, sram + rows * row_bytes};
  (is_load ? op.reads : op.writes).push_back(d);
  (is_load ? op.writes : op.reads).push_back(s);
  op.dma_bytes = rows * row_bytes;
  op.dma_burst_bytes = rows * ceil_div(row_bytes, c.burst_bytes) * c.burst_bytes;
  return op;
}

Op make_load(const Config &c, int64_t ddr, int64_t sram, int64_t rows, int64_t row_bytes,
             int64_t stride) {
  return transfer(c, "load", true, ddr, sram, rows, row_bytes, stride);
}

Op make_store(const Config &c, int64_t ddr, int64_t sram, int64_t rows, int64_t row_bytes,
              int64_t stride) {
  return transfer(c, "store", false, ddr, sram, rows, row_bytes, stride);
}

Op make_matmul(const Config &c, int64_t a, int64_t b, int64_t cc, int64_t m, int64_t n, int64_t k,
               bool accumulate, bool int8) {
  Op op{Mxu, "mm"};
  op.int8 = int8;
  op.cycles = mxu_cycles(c, m, n, k, int8);
  int64_t in = int8 ? 1 : kF32; // bytes of an input element; the accumulator is 4 either way
  op.reads = {{true, a, a + m * k * in}, {true, b, b + k * n * in}};
  if (accumulate)
    op.reads.push_back({true, cc, cc + m * n * kF32});
  op.writes = {{true, cc, cc + m * n * kF32}};
  op.macs = m * n * k;
  op.padded_macs = ceil_div(m, c.mxu_rows) * c.mxu_rows * ceil_div(n, c.mxu_cols) * c.mxu_cols * k;
  return op;
}

Op make_host(const std::string &name, int64_t src_lo, int64_t src_hi, int64_t dst_lo,
             int64_t dst_hi) {
  Op op{Host, name};
  op.reads = {{false, src_lo, src_hi}};
  op.writes = {{false, dst_lo, dst_hi}};
  op.host_bytes = dst_hi - dst_lo;
  return op;
}

Op make_vpu(const Config &c, const std::string &name, int64_t elements, std::vector<Range> reads,
            std::vector<Range> writes) {
  Op op{Vpu, name};
  op.cycles = vpu_cycles(c, elements);
  op.reads = std::move(reads);
  op.writes = std::move(writes);
  return op;
}

Op make_eltwise(const Config &c, const std::string &name, int64_t buf, int64_t elements,
                int64_t operand, int64_t operand_bytes) {
  Op op{Vpu, name};
  op.cycles = vpu_cycles(c, elements);
  op.reads = {{true, buf, buf + elements * kF32}};
  op.writes = op.reads;
  if (operand >= 0)
    op.reads.push_back({true, operand, operand + operand_bytes});
  return op;
}

bool check_program(const Config &c, const std::vector<Op> &ops, int64_t &peak,
                   std::string &error) {
  peak = 0;
  for (size_t i = 0; i < ops.size(); ++i) {
    for (const auto *list : {&ops[i].reads, &ops[i].writes}) {
      for (const Range &r : *list) {
        if (r.lo >= r.hi) {
          error = "op " + std::to_string(i) + " (" + ops[i].name + "): empty range";
          return false;
        }
        if (!r.sram)
          continue;
        if (r.hi > c.sram_bytes) {
          error = "op " + std::to_string(i) + " (" + ops[i].name + "): bytes up to " +
                  std::to_string(r.hi) + " but SRAM is " + std::to_string(c.sram_bytes);
          return false;
        }
        if (r.lo % c.align) {
          error = "op " + std::to_string(i) + " (" + ops[i].name + "): offset " +
                  std::to_string(r.lo) + " is not " + std::to_string(c.align) + "-aligned";
          return false;
        }
        peak = std::max(peak, r.hi);
      }
    }
  }
  peak = ceil_div(peak, c.align) * c.align;
  return true;
}

Report run(const Config &, const std::vector<Op> &ops) {
  Report r;
  int64_t free_at[4] = {0, 0, 0, 0};
  r.start.reserve(ops.size());
  r.end.reserve(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    const Op &op = ops[i];
    int64_t t = free_at[op.engine];
    for (size_t j = 0; j < i; ++j)
      if (r.end[j] > t && conflict(ops[j], op))
        t = r.end[j];
    r.start.push_back(t);
    r.end.push_back(t + op.cycles);
    free_at[op.engine] = t + op.cycles;
    r.busy[op.engine] += op.cycles;
    r.cycles = std::max(r.cycles, t + op.cycles);
    r.dma_bytes += op.dma_bytes;
    r.dma_burst_bytes += op.dma_burst_bytes;
    r.macs += op.macs;
    r.padded_macs += op.padded_macs;
    r.host_bytes += op.host_bytes;
    if (op.int8)
      r.int8_macs += op.macs;
  }
  FORGE_LOG(Info, "npu-sim") << "ops=" << ops.size() << " cycles=" << r.cycles << " dma_cycles=" << r.busy[0]
                             << " mxu_cycles=" << r.busy[1] << " vpu_cycles=" << r.busy[2] << " dma_bytes=" << r.dma_bytes << " macs=" << r.macs
                             << " host_bytes=" << r.host_bytes;
  return r;
}

double Report::mxu_utilisation(const Config &c) const {
  if (!cycles)
    return 0.0;
  double peak = static_cast<double>(c.mxu_rows * c.mxu_cols);
  double ideal = static_cast<double>(macs - int8_macs) / peak +
                 static_cast<double>(int8_macs) / (peak * static_cast<double>(c.mxu_int8_k));
  return ideal / static_cast<double>(cycles);
}

void exec_matmul(const float *a, const float *b, float *c, int64_t m, int64_t n, int64_t k,
                 bool accumulate) {
  std::vector<float> prod(static_cast<size_t>(m * n), 0.0f);
  for (int64_t i = 0; i < m; ++i)
    for (int64_t p = 0; p < k; ++p) {
      float x = a[i * k + p];
      const float *row = b + p * n;
      float *out = prod.data() + i * n;
      for (int64_t j = 0; j < n; ++j)
        out[j] += x * row[j];
    }
  for (int64_t i = 0; i < m * n; ++i)
    c[i] = accumulate ? c[i] + prod[i] : prod[i];
}

} // namespace npusim
