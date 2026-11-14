#include <cstdio>
#include <fstream>
#include <sstream>

#include "liveness.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using namespace planner;

// Parses `text` and returns its intervals as "name:def-last_use" strings.
static std::vector<std::string> intervals(const std::string &text) {
  std::istringstream in(text);
  Graph g;
  std::string err;
  if (!parse_graph(in, g, err)) {
    std::printf("FAIL: bad test graph: %s\n", err.c_str());
    ++failures;
    return {};
  }
  std::vector<std::string> out;
  for (const Interval &iv : compute_liveness(g))
    out.push_back(g.values[iv.value].name + ":" + std::to_string(iv.def) + "-" +
                  std::to_string(iv.last_use));
  return out;
}

using V = std::vector<std::string>;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::printf("usage: liveness_test worked_example.graph\n");
    return 2;
  }

  // The worked example: A [0,3], B [1,2], C [2,3], D [3,4], E [4,4].
  std::ifstream file(argv[1]);
  Graph g;
  std::string err;
  CHECK(file && parse_graph(file, g, err));
  std::vector<Interval> ivs = compute_liveness(g);
  CHECK(ivs.size() == 5);  // the external input gets none
  const int want[5][2] = {{0, 3}, {1, 2}, {2, 3}, {3, 4}, {4, 4}};
  for (size_t i = 0; i < ivs.size() && i < 5; ++i) {
    CHECK(ivs[i].def == want[i][0] && ivs[i].last_use == want[i][1]);
    // I7: every read happens inside [def, last_use].
    for (size_t t = 0; t < g.ops.size(); ++t)
      for (int r : g.ops[t].reads)
        if (r == ivs[i].value)
          CHECK((int)t >= ivs[i].def && (int)t <= ivs[i].last_use);
  }

  // A value nobody reads is alive only at its own op.
  CHECK((intervals("A = op size=1\nB = op size=1\n") == V{"A:0-0", "B:1-1"}));
  // The last read wins, however many reads there are, and repeats are fine.
  CHECK((intervals("A = op size=1\nB = op A A size=1\nC = op B A size=1\n") ==
         V{"A:0-2", "B:1-2", "C:2-2"}));
  // An output lives to the end, even when it is not the last op.
  CHECK((intervals("A = op size=1\nB = op size=1\nC = op size=1\noutput A\n") ==
         V{"A:0-2", "B:1-1", "C:2-2"}));
  // ... and when it is also read earlier by another op.
  CHECK((intervals("A = op size=1\nB = op A size=1\nC = op size=1\noutput A\n") ==
         V{"A:0-2", "B:1-1", "C:2-2"}));
  // External values are never planned, however often they are read.
  CHECK((intervals("external w\nA = op w size=1\nB = op w A size=1\n") ==
         V{"A:0-1", "B:1-1"}));
  // Zero-size values still get an interval; the allocator decides to skip them.
  CHECK((intervals("A = op size=0\n") == V{"A:0-0"}));
  // No ops, no intervals.
  CHECK(intervals("external x\n").empty());
  CHECK(intervals("").empty());

  // Conflict is inclusive at both ends: [0,3] and [3,4] share op 3.
  CHECK(conflicts({0, 0, 3}, {1, 3, 4}));
  CHECK(!conflicts({0, 0, 2}, {1, 3, 4}));
  CHECK(conflicts({0, 0, 4}, {1, 2, 2}));  // one inside the other
  CHECK(conflicts({1, 2, 2}, {0, 0, 4}));  // symmetric

  std::printf(failures ? "%d failure(s)\n" : "all liveness tests passed\n", failures);
  return failures ? 1 : 0;
}
