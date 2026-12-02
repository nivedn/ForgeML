
#include "plan.h"

#include <algorithm>
#include "liveness.h"
#include "log/forge_log.h"

using namespace std;

namespace planner {

Plan plan_first_fit(const Graph &g, int64_t alignment, Order by) {
  vector<Interval> ivs = compute_liveness(g);
  auto size_of = [&](const Interval &iv) {
    return align_up(g.values[iv.value].size, alignment);
  };

  // ByDef keeps the definition order; BySizeDesc puts the largest first, and
  // ties go to the earlier def so the plan is deterministic.
  vector<Interval> order;
  for (const Interval &iv : ivs)
    if (size_of(iv) > 0)
      order.push_back(iv);
  if (by == Order::BySizeDesc)
    sort(order.begin(), order.end(), [&](const Interval &a, const Interval &b) {
      if (size_of(a) != size_of(b))
        return size_of(a) > size_of(b);
      return a.def < b.def;  // every value has its own def, so this never ties
    });

  Plan plan;
  plan.offset.assign(g.values.size(), 0);
  vector<Interval> placed;  // already placed, in placement order
  for (const Interval &iv : order) {
    // The ranges this value must avoid, lowest offset first.
    vector<Interval> blockers;
    for (const Interval &p : placed)
      if (conflicts(iv, p))
        blockers.push_back(p);
    sort(blockers.begin(), blockers.end(), [&](const Interval &a, const Interval &b) {
      return plan.offset[a.value] < plan.offset[b.value];
    });

    // Slide past blockers until the gap before the next one is big enough.
    int64_t pos = 0;
    for (const Interval &b : blockers) {
      if (plan.offset[b.value] >= pos + size_of(iv))
        break;
      pos = max(pos, plan.offset[b.value] + size_of(b));
    }
    plan.offset[iv.value] = pos;
    plan.peak = max(plan.peak, pos + size_of(iv));
    placed.push_back(iv);
  }
  FORGE_LOG(Debug, "planner") << "first-fit placed=" << placed.size() << " peak=" << plan.peak << " alignment=" << alignment;
  return plan;
}

}  // namespace planner
