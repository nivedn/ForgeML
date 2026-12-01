#pragma once

// The block allocator of the KV-cache manager (docs/kv-cache-design.md, T39): a pool of
// fixed-size blocks, a free list, one block table per sequence, reference counts, and copy on
// write. It manages token slots as opaque units and knows nothing about bytes, layers or heads.
//
// It is the allocator only. Admission control, preemption and the metrics are T40.
//
// A violated precondition is a bug in the caller, not a recoverable condition: it prints the
// condition and aborts (KV_REQUIRE). "Is there space?" is asked through can_admit(),
// append_cost() and blocks_free(), and the caller decides what to do.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#define KV_REQUIRE(cond)                                                              \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "kvcache: precondition failed: %s (%s:%d)\n", #cond,       \
                   __FILE__, __LINE__);                                               \
      std::abort();                                                                   \
    }                                                                                 \
  } while (0)

namespace kvcache {

using BlockId = int32_t;
using SeqId = int64_t;

// What storing one token did, for the caller that owns the KV data.
struct AppendResult {
  BlockId allocated = -1;    // a block was newly taken for the sequence, or -1
  BlockId copied_from = -1;  // the sequence's last block was shared and has been replaced by
                             // `allocated`: the caller must copy this block's data into it
};

class BlockAllocator {
 public:
  // `num_blocks` blocks of `block_size` token slots. `watermark_blocks` are kept free by
  // can_admit() (a margin for the sequences that are already running).
  BlockAllocator(int num_blocks, int block_size, int watermark_blocks = 0);

  int num_blocks() const { return num_blocks_; }
  int block_size() const { return block_size_; }
  int64_t capacity() const { return static_cast<int64_t>(num_blocks_) * block_size_; }
  int blocks_free() const { return static_cast<int>(free_.size()); }
  int watermark_blocks() const { return watermark_; }

  // The longest sequence that can ever be admitted: the pool less the watermark.
  int64_t max_admissible() const {
    return static_cast<int64_t>(num_blocks_ > watermark_ ? num_blocks_ - watermark_ : 0) * block_size_;
  }

  // ceil(tokens / block_size).
  int blocks_needed(int64_t tokens) const;

  // True when `tokens` fit: blocks_needed(tokens) <= blocks_free() - reserve - watermark.
  // `reserve` is the blocks the running sequences still need this step.
  bool can_admit(int64_t tokens, int reserve = 0) const;

  // Starts a sequence holding `tokens` (>= 1) tokens. Takes blocks_needed(tokens) blocks off the
  // free stack, in order. Requires that the sequence does not exist and the blocks are free (the
  // watermark is not checked: that is can_admit()'s job).
  void admit(SeqId seq, int64_t tokens);

  // The blocks storing one more token needs: 1 if the last block is full, or if it is shared and
  // not full (it has to be copied before it is written), otherwise 0.
  int append_cost(SeqId seq) const;

  // Stores one more token. Requires append_cost(seq) <= blocks_free().
  AppendResult append(SeqId seq);

  // `child` shares every block of `parent`: nothing is allocated, every block's count goes up.
  void fork(SeqId parent, SeqId child);

  // Drops the sequence. A block whose reference count reaches 0 goes back on the free stack,
  // in table order.
  void release(SeqId seq);

  // -- Inspection --
  bool has(SeqId seq) const { return seqs_.count(seq) != 0; }
  int64_t tokens(SeqId seq) const;                      // tokens stored
  const std::vector<BlockId> &table(SeqId seq) const;   // physical blocks, in logical order
  int64_t allocated(SeqId seq) const;                   // slots in its blocks
  int ref(BlockId block) const;                         // tables that list the block
  int64_t free_slots() const { return static_cast<int64_t>(free_.size()) * block_size_; }
  // Any free blocks can serve any request (the table maps them), so no free slot is stranded.
  int64_t largest_free() const { return free_slots(); }
  // The free stack, bottom first: the next block handed out is the last element.
  const std::vector<BlockId> &free_stack() const { return free_; }
  std::vector<SeqId> sequences() const;                 // sorted

  // Checks invariants I1 to I3 of the design note (I4, less than a block of waste per sequence,
  // follows from I3). "" when they hold, otherwise a message naming the first that fails.
  std::string check() const;

 private:
  friend struct BlockAllocatorTestAccess;  // lets the tests damage the state to see check() fail

  struct Sequence {
    std::vector<BlockId> table;
    int64_t tokens = 0;
  };

  const Sequence &get(SeqId seq) const;
  Sequence &get(SeqId seq);
  BlockId take();  // pops the free stack and counts one reference

  int num_blocks_, block_size_, watermark_;
  std::vector<BlockId> free_;
  std::vector<int> ref_;
  std::unordered_map<SeqId, Sequence> seqs_;
};

}  // namespace kvcache
