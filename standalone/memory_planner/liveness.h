#pragma once

#include <vector>

#include "graph.h"

namespace planner {

// Decision D1: the lifetime of a value is the inclusive op-index range
// [def, last_use]. Two values conflict when their ranges share an index.
struct Interval {
  int value;     // index into Graph::values
  int def;       // index of the op that defines it
  int last_use;  // index of the last op that reads it (def if never read)
};

// True when the two values are alive at a common op index.
inline bool conflicts(const Interval &a, const Interval &b) {
  return a.def <= b.last_use && b.def <= a.last_use;
}

// One interval per non-external value, in definition order. Outputs live to
// the last op (decision D2). External values are not planned, so they get none.
std::vector<Interval> compute_liveness(const Graph &g);

}  // namespace planner
