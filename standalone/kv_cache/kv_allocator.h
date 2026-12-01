#pragma once

// What the scheduler needs from an allocator, so that the paged allocator and the contiguous
// baselines can be run by the same code (docs/kv-cache-design.md, T40). Sizes are in token slots
// except blocks_free(), which counts the units an append can need (blocks for the paged
// allocator; the contiguous ones never need any).

#include <cstdint>
#include <string>

#include "block_allocator.h"

namespace kvcache {

class KvAllocator {
 public:
  virtual ~KvAllocator() = default;

  virtual int64_t capacity() const = 0;

  // The longest sequence (in tokens) that can ever be admitted, even into an empty memory. The
  // paged allocator keeps a watermark free, so it is the pool less the watermark; a longer
  // request is rejected by the scheduler instead of waiting for ever.
  virtual int64_t max_admissible() const = 0;

  // Whether a sequence of `tokens` fits. `reserve` is the blocks the running sequences still
  // need this step. `prompt` and `output` are the sequence's lengths, which only the baselines
  // that reserve by them (pow2, oracle) look at: a real allocator does not know them.
  virtual bool can_admit(int64_t tokens, int reserve, int64_t prompt, int64_t output) const = 0;
  virtual void admit(SeqId seq, int64_t tokens, int64_t prompt, int64_t output) = 0;

  virtual int append_cost(SeqId seq) const = 0;
  virtual int64_t blocks_free() const = 0;
  virtual void append(SeqId seq) = 0;
  virtual void release(SeqId seq) = 0;

  virtual int64_t allocated(SeqId seq) const = 0;  // slots held by the sequence
  virtual int64_t filled(SeqId seq) const = 0;     // slots holding tokens
  virtual int64_t free_slots() const = 0;
  virtual int64_t largest_free() const = 0;        // slots in the largest free extent

  virtual std::string check() const = 0;           // "" or the first invariant that fails
};

// The paged allocator, as a KvAllocator.
class PagedKvAllocator : public KvAllocator {
 public:
  PagedKvAllocator(int num_blocks, int block_size, int watermark_blocks = 0)
      : a_(num_blocks, block_size, watermark_blocks) {}

  const BlockAllocator &blocks() const { return a_; }

  int64_t capacity() const override { return a_.capacity(); }
  int64_t max_admissible() const override { return a_.max_admissible(); }
  bool can_admit(int64_t tokens, int reserve, int64_t, int64_t) const override {
    return a_.can_admit(tokens, reserve);
  }
  void admit(SeqId seq, int64_t tokens, int64_t, int64_t) override { a_.admit(seq, tokens); }
  int append_cost(SeqId seq) const override { return a_.append_cost(seq); }
  int64_t blocks_free() const override { return a_.blocks_free(); }
  void append(SeqId seq) override { a_.append(seq); }
  void release(SeqId seq) override { a_.release(seq); }
  int64_t allocated(SeqId seq) const override { return a_.allocated(seq); }
  int64_t filled(SeqId seq) const override { return a_.tokens(seq); }
  int64_t free_slots() const override { return a_.free_slots(); }
  int64_t largest_free() const override { return a_.largest_free(); }
  std::string check() const override { return a_.check(); }

 private:
  BlockAllocator a_;
};

}  // namespace kvcache
