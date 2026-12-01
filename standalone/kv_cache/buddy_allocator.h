#pragma once

// The contiguous baseline with the placement the PagedAttention paper's baselines use: a buddy
// allocator (docs/kv-cache-design.md, D9; paper section 6.1). A reservation is rounded up to a
// power of two and placed in an aligned block of that size; a block is split in halves to make
// room and a freed block is merged with its buddy when that is free too. The capacity need not be
// a power of two: it is cut into aligned power-of-two chunks, largest first (15,728 = 8192 + 4096 +
// 2048 + 1024 + 256 + 64 + 32 + 16), and the largest chunk is the longest reservation there can be.
//
// The reservation policies are those of ContiguousAllocator (Max, Pow2, Oracle), then rounded up.
// The rounding is more internal fragmentation, and the splitting strands more memory than first
// fit does: that is what the paper's baselines suffered and first fit does not.

#include <cstdint>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "contiguous_allocator.h"
#include "kv_allocator.h"

namespace kvcache {

class BuddyAllocator : public KvAllocator {
 public:
  BuddyAllocator(int64_t capacity, Reservation policy, int64_t max_len);

  // The slots reserved for a sequence of these lengths: the policy's, rounded up to a power of
  // two, and at most the largest chunk.
  int64_t reservation(int64_t prompt, int64_t output) const;

  int64_t capacity() const override { return capacity_; }
  int64_t max_admissible() const override { return largest_chunk_; }
  bool can_admit(int64_t tokens, int reserve, int64_t prompt, int64_t output) const override;
  void admit(SeqId seq, int64_t tokens, int64_t prompt, int64_t output) override;
  int append_cost(SeqId) const override { return 0; }
  int64_t blocks_free() const override { return INT64_MAX / 4; }
  void append(SeqId seq) override;
  void release(SeqId seq) override;
  int64_t allocated(SeqId seq) const override { return get(seq).size; }
  int64_t filled(SeqId seq) const override { return get(seq).tokens; }
  int64_t free_slots() const override;
  int64_t largest_free() const override;
  std::string check() const override;

  // The free blocks as (start, size), sorted by start; where a sequence's block starts.
  std::vector<std::pair<int64_t, int64_t>> free_blocks() const;
  int64_t start_of(SeqId seq) const { return get(seq).start; }

 private:
  friend struct BuddyTestAccess;  // lets the tests damage the state to see check() fail

  struct Held {
    int64_t start = 0, size = 0, tokens = 0;
  };
  const Held &get(SeqId seq) const;
  static int order_of(int64_t size);  // the smallest k with 2^k >= size
  int first_order_with_room(int order) const;  // the smallest order >= `order` with a free block, or -1

  int64_t capacity_, max_len_, largest_chunk_;
  Reservation policy_;
  std::vector<std::set<int64_t>> free_;  // free_[k]: the starts of the free blocks of size 2^k
  std::unordered_map<SeqId, Held> held_;
};

}  // namespace kvcache
