#include "buddy_allocator.h"

#include <algorithm>

namespace kvcache {

static int64_t pow2_ceil(int64_t n) {
  int64_t p = 1;
  while (p < n)
    p <<= 1;
  return p;
}

int BuddyAllocator::order_of(int64_t size) {
  int k = 0;
  while ((int64_t{1} << k) < size)
    ++k;
  return k;
}

BuddyAllocator::BuddyAllocator(int64_t capacity, Reservation policy, int64_t max_len)
    : capacity_(capacity), max_len_(max_len), largest_chunk_(0), policy_(policy), free_(63) {
  KV_REQUIRE(capacity >= 1 && max_len >= 1);
  int64_t position = 0;
  for (int k = 62; k >= 0; --k)
    if (capacity & (int64_t{1} << k)) {
      free_[k].insert(position);
      position += int64_t{1} << k;
      if (largest_chunk_ == 0)
        largest_chunk_ = int64_t{1} << k;
    }
  KV_REQUIRE(pow2_ceil(max_len) <= largest_chunk_);  // a sequence of the maximum length must fit
}

int64_t BuddyAllocator::reservation(int64_t prompt, int64_t output) const {
  int64_t size = 0;
  switch (policy_) {
  case Reservation::Max:
    size = max_len_;
    break;
  case Reservation::Pow2:
    size = std::min(max_len_, prompt + pow2_ceil(output));
    break;
  case Reservation::Oracle:
    size = prompt + output;
    break;
  }
  return std::min(pow2_ceil(size), largest_chunk_);
}

int BuddyAllocator::first_order_with_room(int order) const {
  for (int k = order; k < static_cast<int>(free_.size()); ++k)
    if (!free_[k].empty())
      return k;
  return -1;
}

const BuddyAllocator::Held &BuddyAllocator::get(SeqId seq) const {
  auto it = held_.find(seq);
  KV_REQUIRE(it != held_.end());
  return it->second;
}

bool BuddyAllocator::can_admit(int64_t, int, int64_t prompt, int64_t output) const {
  return first_order_with_room(order_of(reservation(prompt, output))) >= 0;
}

void BuddyAllocator::admit(SeqId seq, int64_t tokens, int64_t prompt, int64_t output) {
  KV_REQUIRE(!held_.count(seq));
  const int64_t size = reservation(prompt, output);
  KV_REQUIRE(tokens >= 1 && tokens <= size);
  const int want = order_of(size);
  int k = first_order_with_room(want);
  KV_REQUIRE(k >= 0);
  const int64_t start = *free_[k].begin();  // the lowest start: deterministic
  free_[k].erase(free_[k].begin());
  while (k > want) {  // split: keep the lower half, the upper half is free
    --k;
    free_[k].insert(start + (int64_t{1} << k));
  }
  held_.emplace(seq, Held{start, size, tokens});
}

void BuddyAllocator::append(SeqId seq) {
  auto it = held_.find(seq);
  KV_REQUIRE(it != held_.end());
  KV_REQUIRE(it->second.tokens < it->second.size);  // it grew past its reservation
  ++it->second.tokens;
}

void BuddyAllocator::release(SeqId seq) {
  auto it = held_.find(seq);
  KV_REQUIRE(it != held_.end());
  int64_t start = it->second.start;
  int k = order_of(it->second.size);
  held_.erase(it);
  for (; k < static_cast<int>(free_.size()) - 1; ++k) {  // merge with the buddy while it is free
    int64_t buddy = start ^ (int64_t{1} << k);
    auto b = free_[k].find(buddy);
    if (b == free_[k].end())
      break;
    free_[k].erase(b);
    start = std::min(start, buddy);
  }
  free_[k].insert(start);
}

int64_t BuddyAllocator::free_slots() const {
  int64_t total = 0;
  for (size_t k = 0; k < free_.size(); ++k)
    total += static_cast<int64_t>(free_[k].size()) << k;
  return total;
}

int64_t BuddyAllocator::largest_free() const {
  for (int k = static_cast<int>(free_.size()) - 1; k >= 0; --k)
    if (!free_[k].empty())
      return int64_t{1} << k;
  return 0;
}

std::vector<std::pair<int64_t, int64_t>> BuddyAllocator::free_blocks() const {
  std::vector<std::pair<int64_t, int64_t>> blocks;
  for (size_t k = 0; k < free_.size(); ++k)
    for (int64_t start : free_[k])
      blocks.push_back({start, int64_t{1} << k});
  std::sort(blocks.begin(), blocks.end());
  return blocks;
}

std::string BuddyAllocator::check() const {
  // The free blocks and the held ones tile the capacity with no gap and no overlap.
  std::vector<std::pair<int64_t, int64_t>> spans;
  for (size_t k = 0; k < free_.size(); ++k)
    for (int64_t start : free_[k]) {
      if (start % (int64_t{1} << k) != 0)
        return "I5: the free block at " + std::to_string(start) + " is not aligned to its size " +
               std::to_string(int64_t{1} << k);
      spans.push_back({start, int64_t{1} << k});
    }
  for (const auto &kv : held_) {
    const Held &h = kv.second;
    if (h.size != pow2_ceil(h.size) || h.start % h.size != 0)
      return "I5: sequence " + std::to_string(kv.first) + " holds a block that is not an aligned power of two";
    if (h.tokens < 1 || h.tokens > h.size)
      return "I5: sequence " + std::to_string(kv.first) + " holds " + std::to_string(h.tokens) +
             " tokens in " + std::to_string(h.size);
    spans.push_back({h.start, h.size});
  }
  std::sort(spans.begin(), spans.end());
  int64_t next = 0;
  for (const auto &s : spans) {
    if (s.first != next)
      return "I5: " + std::string(s.first < next ? "overlap" : "gap") + " at slot " + std::to_string(next);
    next = s.first + s.second;
  }
  if (next != capacity_)
    return "I5: the blocks end at slot " + std::to_string(next) + ", not at the capacity";
  // Merged: no free block has a free buddy of the same size.
  for (size_t k = 0; k + 1 < free_.size(); ++k)
    for (int64_t start : free_[k])
      if (free_[k].count(start ^ (int64_t{1} << k)))
        return "I5: the free blocks at " + std::to_string(start) + " and " +
               std::to_string(start ^ (int64_t{1} << k)) + " are buddies and not merged";
  return "";
}

}  // namespace kvcache
