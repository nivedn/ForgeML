#include "liveness.h"

#include <algorithm>

using namespace std;

namespace planner {

vector<Interval> compute_liveness(const Graph &g) {
  const int n = static_cast<int>(g.ops.size());
  vector<int> last_use(g.values.size(), -1);  // -1: not yet read
  for (int i = 0; i < n; ++i)
    for (int v : g.ops[i].reads)
      last_use[v] = std::max(last_use[v], i);

  vector<Interval> out;
  for (int i = 0; i < n; ++i) {
    int v = g.ops[i].result;
    int end = max(i, last_use[v]);
    if (g.values[v].output)
      end = n - 1;
    out.push_back({v, i, end});
  }
  return out;
}

}  // namespace planner
