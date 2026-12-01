#pragma once

// The baselines of the benchmark: one contiguous extent per sequence, reserved when it is
// admitted, first fit with coalescing (docs/kv-cache-design.md, D9). `policy` is how much it
// reserves:
//   Max     the model's maximum length
//   Pow2    the prompt plus the output rounded up to a power of two (at most the maximum length)
//   Oracle  exactly the prompt plus the output (needs the future: an upper bound, not a design)
// A sequence never grows past its reservation, so appending needs nothing and never fails.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kv_allocator.h"

namespace kvcache {

enum class Reservation { Max, Pow2, Oracle };

class ContiguousAllocator : public KvAllocator {
 public:
  ContiguousAllocator(int64_t capacity, Reservation policy, int64_t max_len);

  // The slots reserved for a sequence of these lengths.
  int64_t reservation(int64_t prompt, int64_t output) const;

  int64_t capacity() const override { return capacity_; }
  int64_t max_admissible() const override { return capacity_; }
  bool can_admit(int64_t tokens, int reserve, int64_t prompt, int64_t output) const override;
  void admit(SeqId seq, int64_t tokens, int64_t prompt, int64_t output) override;
  int append_cost(SeqId) const override { return 0; }  // the reservation is already ours
  int64_t blocks_free() const override { return INT64_MAX / 4; }
  void append(SeqId seq) override;
  void release(SeqId seq) override;
  int64_t allocated(SeqId seq) const override { return get(seq).size; }
  int64_t filled(SeqId seq) const override { return get(seq).tokens; }
  int64_t free_slots() const override;
  int64_t largest_free() const override;
  std::string check() const override;

  // The free extents as (start, length), sorted by start and coalesced.
  const std::vector<std::pair<int64_t, int64_t>> &extents() const { return free_; }

 private:
  friend struct ContiguousTestAccess;  // lets the tests damage the state to see check() fail

  struct Held {
    int64_t start = 0, size = 0, tokens = 0;
  };
  const Held &get(SeqId seq) const;
  int fit(int64_t size) const;  // index of the first free extent that holds `size`, or -1

  int64_t capacity_, max_len_;
  Reservation policy_;
  std::vector<std::pair<int64_t, int64_t>> free_;
  std::unordered_map<SeqId, Held> held_;
};

}  // namespace kvcache
