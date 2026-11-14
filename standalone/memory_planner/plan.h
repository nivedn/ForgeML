#pragma once

#include <cstdint>
#include <vector>

#include "graph.h"

namespace planner {

struct Plan {
  // Indexed like Graph::values. External and zero-size values are not placed
  // and keep offset 0.
  std::vector<int64_t> offset;
  int64_t peak = 0;  // arena size in bytes: the highest offset + aligned size
};

// Rounds `size` up to a multiple of `alignment` (decision D4).
inline int64_t align_up(int64_t size, int64_t alignment) {
  return (size + alignment - 1) / alignment * alignment;
}

// Decision D3: greedy by size. Places the largest values first, each at the
// lowest offset that avoids every already-placed value alive at the same time.
// `alignment` must be >= 1.
Plan plan_greedy(const Graph &g, int64_t alignment = 64);

}  // namespace planner
