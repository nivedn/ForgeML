#pragma once

#include <cstdint>
#include <string>

#include "plan.h"

namespace planner {

// Sum of the aligned sizes of every planned value: the "no reuse" memory use.
int64_t total_size(const Graph &g, int64_t alignment);

// The most bytes alive at any one op index. No plan can have a smaller peak.
int64_t lower_bound(const Graph &g, int64_t alignment);

// Checks invariants I1 to I5 from the design note. Returns "" when the plan is
// valid, otherwise a message naming the first invariant that fails.
std::string check_plan(const Graph &g, const Plan &plan, int64_t alignment);

}  // namespace planner
