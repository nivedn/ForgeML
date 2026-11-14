#include "check.h"

#include <algorithm>

#include "liveness.h"

using namespace std;

namespace planner {

int64_t total_size(const Graph &g, int64_t alignment) {
  int64_t sum = 0;
  for (const Interval &iv : compute_liveness(g))
    sum += align_up(g.values[iv.value].size, alignment);
  return sum;
}

int64_t lower_bound(const Graph &g, int64_t alignment) {
  vector<Interval> ivs = compute_liveness(g);
  int64_t best = 0;
  for (size_t t = 0; t < g.ops.size(); ++t) {
    int64_t live = 0;
    for (const Interval &iv : ivs)
      if (iv.def <= static_cast<int>(t) && static_cast<int>(t) <= iv.last_use)
        live += align_up(g.values[iv.value].size, alignment);
    best = max(best, live);
  }
  return best;
}

string check_plan(const Graph &g, const Plan &plan, int64_t alignment) {
  if (plan.offset.size() != g.values.size())
    return "plan has the wrong number of offsets";

  vector<Interval> ivs = compute_liveness(g);
  auto size_of = [&](const Interval &iv) {
    return align_up(g.values[iv.value].size, alignment);
  };
  auto name = [&](const Interval &iv) { return g.values[iv.value].name; };

  int64_t highest_end = 0;
  for (size_t i = 0; i < ivs.size(); ++i) {
    int64_t off = plan.offset[ivs[i].value], size = size_of(ivs[i]);
    if (size == 0)
      continue;  // zero-size values take no space
    if (off % alignment != 0)
      return "I3: " + name(ivs[i]) + " is not aligned";
    if (off < 0 || off + size > plan.peak)
      return "I2: " + name(ivs[i]) + " is outside the arena";
    highest_end = std::max(highest_end, off + size);

    for (size_t j = 0; j < i; ++j) {
      int64_t other = plan.offset[ivs[j].value], other_size = size_of(ivs[j]);
      if (other_size > 0 && conflicts(ivs[i], ivs[j]) && off < other + other_size &&
          other < off + size)
        return "I1: " + name(ivs[i]) + " overlaps " + name(ivs[j]);
    }
  }
  if (plan.peak != highest_end)
    return "I2: peak is not the highest end of any value";
  if (plan.peak < lower_bound(g, alignment))
    return "I4: peak is below the lower bound";
  if (plan.peak > total_size(g, alignment))
    return "I5: peak is above the no-reuse total";
  return "";
}

}  // namespace planner
