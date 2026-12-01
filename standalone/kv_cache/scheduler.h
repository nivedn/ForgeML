#pragma once

// Admission, preemption and the fragmentation metrics (docs/kv-cache-design.md, T40): the step
// algorithm of the design, run on any KvAllocator. It is the scheduler of the simulator; the
// trace file format and the workload generator are T41.
//
// Each step is one decode iteration:
//   1. Make room. While the blocks the running sequences need exceed the free ones, preempt the
//      latest arrival: it loses all its blocks and waits, in arrival order, to be recomputed.
//   2. Admit. If nothing was preempted, admit waiting requests first come first served while
//      they fit, leaving the running sequences the blocks they need this step.
//   3. Decode. Every running sequence that was not just admitted stores one token; those that
//      have generated all their output leave.
// A request that could never be admitted (prompt + output over what the allocator can ever hold,
// KvAllocator::max_admissible(), or over the maximum length) is rejected on arrival. That makes
// a deadlock unreachable: with nothing running the memory is empty and every request that was
// let in fits it. The check stays as a guard against a broken allocator, and the run then stops
// with an error.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "kv_allocator.h"

namespace kvcache {

struct Request {
  int64_t id = 0;
  int64_t arrival = 0;  // the step it arrives at
  int64_t prompt = 0;   // prompt length in tokens
  int64_t output = 0;   // tokens it generates (known to the workload, not to the allocator)
};

// What one step looked like, measured after the running sequences stored their token and before
// the finished ones left. Sizes are in token slots.
struct StepRecord {
  int64_t step = 0;
  std::vector<std::string> events;  // "admit 3", "preempt 5", "finish 2", in the order they happened
  int64_t batch = 0;                // running sequences
  int64_t filled = 0;               // slots holding tokens
  int64_t reserved = 0;             // allocated, will still be filled by the same sequence
  int64_t internal = 0;             // allocated, will never be filled
  int64_t unallocated = 0;          // free
  int64_t external = 0;             // free slots that are not in the largest free extent
  bool saturated = false;           // a request was still waiting at the end of the step
  int64_t prefill = 0;              // tokens run through the prompt phase (new and resumed)
};

// What happened to one request, in steps. -1: it never happened (a rejected request is never
// admitted and never finishes).
struct RequestOutcome {
  int64_t id = 0, arrival = 0, prompt = 0, output = 0;
  int64_t first_admit = -1;  // the step it was first admitted
  int64_t finish = -1;       // the step it generated its last token
  int64_t preemptions = 0;
  bool rejected = false;
};

struct SimResult {
  int64_t steps = 0, finished = 0, rejected = 0, preemptions = 0;
  int64_t recomputed = 0;  // tokens run through the prompt phase again after a preemption
  int64_t tokens_generated = 0;
  std::string error;       // "" or why the run stopped early
  std::vector<StepRecord> records;
  std::vector<RequestOutcome> outcomes;  // every request, in (arrival, id) order

  // Time in decode iterations: one per step, plus prefill / phi for the prompt-phase tokens (the
  // cost model of D11). phi == 0: prefill is free.
  double elapsed(int64_t phi = 0) const;
  double throughput(int64_t phi = 0) const;  // tokens generated per decode iteration of time

  // The time (in decode iterations, cost model above) at the end of step `step`; step -1 is 0.
  double time_after(int64_t step, int64_t phi = 0) const;

  // Normalized latency of the finished requests: (the time from the start of the step it arrived
  // at to the end of the step it finished) / its output length. It is what the paper reports
  // (section 6.1); here the time is in decode iterations. nullopt when nothing finished.
  std::optional<double> mean_normalized_latency(int64_t phi = 0) const;
  std::optional<double> normalized_latency_percentile(double p, int64_t phi = 0) const;  // p in (0, 1]

  // Over the steps with a running sequence (the saturated ones, or all): the mean number of
  // allocated slots that hold no token yet, per running sequence. The paper bounds it by one block;
  // with fixed-size blocks it is (block size - 1) / 2 in expectation.
  std::optional<double> mean_unfilled_per_sequence(bool saturated_only = true) const;

  // Averages over the saturated steps (those that ended with a request waiting), or over all
  // steps. nullopt when no step qualifies: the workload is too small to fill the memory.
  std::optional<double> mean_batch(bool saturated_only = true) const;
  struct Shares {
    double token_states = 0, reservation = 0, internal = 0, unallocated = 0;
  };
  std::optional<Shares> shares(bool saturated_only = true) const;
};

// Runs `requests` to completion on `allocator`. With `check`, the allocator's invariants are
// verified after every step and a violation aborts.
SimResult simulate(KvAllocator &allocator, std::vector<Request> requests, int64_t max_len,
                   bool check = false);

// The default admission margin of the paged allocator: 4% of the pool, rounded up. It is the
// watermark with the smallest worst-case loss of throughput across the workloads and prefill
// speeds tried (docs/kv-cache-design.md, D8); it is a default, not a law.
int default_watermark_blocks(int num_blocks);

}  // namespace kvcache
