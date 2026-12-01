#include "contiguous_allocator.h"

#include <algorithm>

namespace kvcache {

static int64_t pow2_ceil(int64_t n) {
  int64_t p = 1;
  while (p < n)
    p <<= 1;
  return p;
}

ContiguousAllocator::ContiguousAllocator(int64_t capacity, Reservation policy, int64_t max_len)
    : capacity_(capacity), max_len_(max_len), policy_(policy) {
  KV_REQUIRE(capacity >= 1 && max_len >= 1);
  KV_REQUIRE(max_len <= capacity);  // a sequence of the maximum length must fit the memory
  free_.push_back({0, capacity});
}

int64_t ContiguousAllocator::reservation(int64_t prompt, int64_t output) const {
  switch (policy_) {
  case Reservation::Max:
    return max_len_;
  case Reservation::Pow2:
    return std::min(max_len_, prompt + pow2_ceil(output));
  case Reservation::Oracle:
    return prompt + output;
  }
  return max_len_;
}

int ContiguousAllocator::fit(int64_t size) const {
  for (size_t i = 0; i < free_.size(); ++i)
    if (free_[i].second >= size)
      return static_cast<int>(i);
  return -1;
}

const ContiguousAllocator::Held &ContiguousAllocator::get(SeqId seq) const {
  auto it = held_.find(seq);
  KV_REQUIRE(it != held_.end());
  return it->second;
}

bool ContiguousAllocator::can_admit(int64_t, int, int64_t prompt, int64_t output) const {
  return fit(reservation(prompt, output)) >= 0;
}

void ContiguousAllocator::admit(SeqId seq, int64_t tokens, int64_t prompt, int64_t output) {
  KV_REQUIRE(!held_.count(seq));
  int64_t size = reservation(prompt, output);
  int i = fit(size);
  KV_REQUIRE(i >= 0);
  KV_REQUIRE(tokens >= 1 && tokens <= size);
  Held h;
  h.start = free_[i].first;
  h.size = size;
  h.tokens = tokens;
  if (free_[i].second == size)
    free_.erase(free_.begin() + i);
  else
    free_[i] = {free_[i].first + size, free_[i].second - size};
  held_.emplace(seq, h);
}

void ContiguousAllocator::append(SeqId seq) {
  auto it = held_.find(seq);
  KV_REQUIRE(it != held_.end());
  KV_REQUIRE(it->second.tokens < it->second.size);  // it grew past its reservation
  ++it->second.tokens;
}

void ContiguousAllocator::release(SeqId seq) {
  auto it = held_.find(seq);
  KV_REQUIRE(it != held_.end());
  free_.push_back({it->second.start, it->second.size});
  held_.erase(it);
  std::sort(free_.begin(), free_.end());
  std::vector<std::pair<int64_t, int64_t>> merged;
  for (const auto &e : free_) {
    if (!merged.empty() && merged.back().first + merged.back().second == e.first)
      merged.back().second += e.second;
    else
      merged.push_back(e);
  }
  free_ = std::move(merged);
}

int64_t ContiguousAllocator::free_slots() const {
  int64_t total = 0;
  for (const auto &e : free_)
    total += e.second;
  return total;
}

int64_t ContiguousAllocator::largest_free() const {
  int64_t best = 0;
  for (const auto &e : free_)
    best = std::max(best, e.second);
  return best;
}

std::string ContiguousAllocator::check() const {
  // I5: the free extents and the reserved ones tile the capacity with no gap and no overlap.
  std::vector<std::pair<int64_t, int64_t>> spans = free_;
  for (const auto &kv : held_)
    spans.push_back({kv.second.start, kv.second.size});
  std::sort(spans.begin(), spans.end());
  int64_t next = 0;
  for (const auto &s : spans) {
    if (s.first != next)
      return "I5: " + std::string(s.first < next ? "overlap" : "gap") + " at slot " +
             std::to_string(next);
    next = s.first + s.second;
  }
  if (next != capacity_)
    return "I5: the extents end at slot " + std::to_string(next) + ", not at the capacity";
  // Free extents are coalesced: no two are adjacent.
  for (size_t i = 1; i < free_.size(); ++i)
    if (free_[i - 1].first + free_[i - 1].second >= free_[i].first)
      return "I5: free extents " + std::to_string(i - 1) + " and " + std::to_string(i) +
             " touch or overlap";
  for (const auto &kv : held_)
    if (kv.second.tokens < 1 || kv.second.tokens > kv.second.size)
      return "I5: sequence " + std::to_string(kv.first) + " holds " +
             std::to_string(kv.second.tokens) + " tokens in " + std::to_string(kv.second.size);
  return "";
}

}  // namespace kvcache
