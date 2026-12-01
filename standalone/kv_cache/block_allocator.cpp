#include "block_allocator.h"

#include <algorithm>

namespace kvcache {

BlockAllocator::BlockAllocator(int num_blocks, int block_size, int watermark_blocks)
    : num_blocks_(num_blocks), block_size_(block_size), watermark_(watermark_blocks),
      ref_(num_blocks > 0 ? num_blocks : 0, 0) {
  KV_REQUIRE(num_blocks >= 1 && block_size >= 1 && watermark_blocks >= 0);
  // A stack with block 0 on top: the first block handed out is 0 (decision D3).
  free_.reserve(num_blocks);
  for (BlockId b = num_blocks - 1; b >= 0; --b)
    free_.push_back(b);
}

int BlockAllocator::blocks_needed(int64_t tokens) const {
  KV_REQUIRE(tokens >= 0);
  return static_cast<int>((tokens + block_size_ - 1) / block_size_);
}

bool BlockAllocator::can_admit(int64_t tokens, int reserve) const {
  return blocks_needed(tokens) <= blocks_free() - reserve - watermark_;
}

const BlockAllocator::Sequence &BlockAllocator::get(SeqId seq) const {
  auto it = seqs_.find(seq);
  KV_REQUIRE(it != seqs_.end());
  return it->second;
}

BlockAllocator::Sequence &BlockAllocator::get(SeqId seq) {
  auto it = seqs_.find(seq);
  KV_REQUIRE(it != seqs_.end());
  return it->second;
}

BlockId BlockAllocator::take() {
  KV_REQUIRE(!free_.empty());
  BlockId b = free_.back();
  free_.pop_back();
  ++ref_[b];
  return b;
}

void BlockAllocator::admit(SeqId seq, int64_t tokens) {
  KV_REQUIRE(!has(seq));
  KV_REQUIRE(tokens >= 1);
  int needed = blocks_needed(tokens);
  KV_REQUIRE(needed <= blocks_free());
  Sequence s;
  s.tokens = tokens;
  s.table.reserve(needed);
  for (int i = 0; i < needed; ++i)
    s.table.push_back(take());
  seqs_.emplace(seq, std::move(s));
}

int BlockAllocator::append_cost(SeqId seq) const {
  const Sequence &s = get(seq);
  bool full = s.tokens == static_cast<int64_t>(s.table.size()) * block_size_;
  return full || ref_[s.table.back()] > 1 ? 1 : 0;
}

AppendResult BlockAllocator::append(SeqId seq) {
  KV_REQUIRE(append_cost(seq) <= blocks_free());
  Sequence &s = get(seq);
  AppendResult result;
  bool full = s.tokens == static_cast<int64_t>(s.table.size()) * block_size_;
  if (full) {  // the last block is full: a new one
    result.allocated = take();
    s.table.push_back(result.allocated);
  } else if (ref_[s.table.back()] > 1) {  // shared and not full: copy it, then write
    BlockId old = s.table.back();
    --ref_[old];
    result.copied_from = old;
    result.allocated = take();
    s.table.back() = result.allocated;
  }
  ++s.tokens;
  return result;
}

void BlockAllocator::fork(SeqId parent, SeqId child) {
  KV_REQUIRE(has(parent));
  KV_REQUIRE(!has(child));
  Sequence copy = get(parent);  // the table and the token count
  for (BlockId b : copy.table)
    ++ref_[b];
  seqs_.emplace(child, std::move(copy));
}

void BlockAllocator::release(SeqId seq) {
  Sequence &s = get(seq);
  for (BlockId b : s.table) {
    KV_REQUIRE(ref_[b] > 0);
    if (--ref_[b] == 0)
      free_.push_back(b);
  }
  seqs_.erase(seq);
}

int64_t BlockAllocator::tokens(SeqId seq) const { return get(seq).tokens; }

const std::vector<BlockId> &BlockAllocator::table(SeqId seq) const { return get(seq).table; }

int64_t BlockAllocator::allocated(SeqId seq) const {
  return static_cast<int64_t>(get(seq).table.size()) * block_size_;
}

int BlockAllocator::ref(BlockId block) const {
  KV_REQUIRE(block >= 0 && block < num_blocks_);
  return ref_[block];
}

std::vector<SeqId> BlockAllocator::sequences() const {
  std::vector<SeqId> ids;
  ids.reserve(seqs_.size());
  for (const auto &kv : seqs_)
    ids.push_back(kv.first);
  std::sort(ids.begin(), ids.end());
  return ids;
}

std::string BlockAllocator::check() const {
  // I2: every block's count is the number of table entries that list it.
  std::vector<int> listed(num_blocks_, 0);
  for (const auto &kv : seqs_)
    for (BlockId b : kv.second.table) {
      if (b < 0 || b >= num_blocks_)
        return "I2: sequence " + std::to_string(kv.first) + " lists block " +
               std::to_string(b) + ", which does not exist";
      ++listed[b];
    }
  for (int b = 0; b < num_blocks_; ++b)
    if (listed[b] != ref_[b])
      return "I2: block " + std::to_string(b) + " is listed " + std::to_string(listed[b]) +
             " times but has count " + std::to_string(ref_[b]);

  // I1: a block is on the free stack exactly when nothing references it, and only once.
  std::vector<int> on_stack(num_blocks_, 0);
  for (BlockId b : free_) {
    if (b < 0 || b >= num_blocks_)
      return "I1: the free stack holds block " + std::to_string(b) + ", which does not exist";
    ++on_stack[b];
  }
  for (int b = 0; b < num_blocks_; ++b) {
    if (on_stack[b] > 1)
      return "I1: block " + std::to_string(b) + " is on the free stack " +
             std::to_string(on_stack[b]) + " times";
    if ((on_stack[b] == 1) != (ref_[b] == 0))
      return "I1: block " + std::to_string(b) +
             (ref_[b] == 0 ? " is unreferenced but not free" : " is referenced and free");
  }

  for (const auto &kv : seqs_) {
    const Sequence &s = kv.second;
    // I3: exactly ceil(tokens / block_size) blocks. I4, that a sequence wastes less than a block,
    // follows from it, so it needs no check of its own.
    if (static_cast<int>(s.table.size()) != blocks_needed(s.tokens))
      return "I3: sequence " + std::to_string(kv.first) + " has " +
             std::to_string(s.table.size()) + " blocks for " + std::to_string(s.tokens) +
             " tokens";
  }
  return "";
}

}  // namespace kvcache
