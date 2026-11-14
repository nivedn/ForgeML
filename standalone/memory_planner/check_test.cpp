#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>

#include "check.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using namespace planner;

// Expects check_plan to reject `plan` with a message starting with `tag`.
static void expect_rejected(const Graph &g, const Plan &plan, int64_t alignment,
                            const std::string &tag) {
  std::string msg = check_plan(g, plan, alignment);
  if (msg.rfind(tag, 0) != 0) {
    std::printf("FAIL: expected %s, got \"%s\"\n", tag.c_str(), msg.c_str());
    ++failures;
  }
}

// A random graph: a few external values, then ops that read earlier values.
static Graph random_graph(std::mt19937 &rng) {
  auto pick = [&](int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
  };
  Graph g;
  for (int i = 0, n = pick(0, 3); i < n; ++i)
    g.values.push_back({"x" + std::to_string(i), 0, true, false});
  for (int i = 0, n = pick(0, 30); i < n; ++i) {
    Op op;
    for (int r = 0, k = pick(0, 3); r < k && !g.values.empty(); ++r)
      op.reads.push_back(pick(0, static_cast<int>(g.values.size()) - 1));
    op.result = static_cast<int>(g.values.size());
    // Mostly small sizes, sometimes zero, sometimes one huge value.
    int64_t size = pick(0, 9) == 0 ? 0 : pick(1, 8) * 8 * (pick(0, 9) == 0 ? 50 : 1);
    g.values.push_back({"v" + std::to_string(i), size, false, pick(0, 5) == 0});
    g.ops.push_back(op);
  }
  return g;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::printf("usage: check_test worked_example.graph\n");
    return 2;
  }

  // The worked example: lower bound 900, no-reuse total 1200, and the plan is valid.
  std::ifstream file(argv[1]);
  Graph g;
  std::string err;
  CHECK(file && parse_graph(file, g, err));
  CHECK(lower_bound(g, 1) == 900);
  CHECK(total_size(g, 1) == 1200);
  Plan good = plan_greedy(g, 1);
  CHECK(check_plan(g, good, 1) == "");

  // The checker must reject each kind of broken plan (values: input, A..E).
  Plan bad = good;
  bad.offset[2] = 100;  // B (200 bytes) now overlaps A at 0..400
  expect_rejected(g, bad, 1, "I1");
  bad = good;
  bad.peak = 800;  // D ends at 800 and C at 900, so C is outside
  expect_rejected(g, bad, 1, "I2");
  bad = good;
  bad.peak = 1000;  // bigger than the highest end (900)
  expect_rejected(g, bad, 1, "I2");
  bad = good;
  bad.offset[5] = 3;  // E misaligned for alignment 4
  expect_rejected(g, bad, 4, "I3");
  expect_rejected(g, Plan{{0, 0, 0, 0, 0, 0}, 400}, 1, "I1");  // all stacked at 0
  CHECK(check_plan(g, Plan{}, 1).rfind("plan has", 0) == 0);
  // The lower bound is the best any plan can do, so peak < 900 must also fail.
  expect_rejected(g, Plan{{0, 0, 0, 0, 0, 0}, 0}, 1, "I2");

  // I4 and I5 on a graph where the other checks pass: two values never alive together.
  std::istringstream two("A = op size=10\nB = op size=10\noutput B\n");
  Graph g2;
  CHECK(parse_graph(two, g2, err));
  CHECK(lower_bound(g2, 1) == 10 && total_size(g2, 1) == 20);
  CHECK(check_plan(g2, Plan{{0, 10}, 20}, 1) == "");
  CHECK(check_plan(g2, plan_greedy(g2, 1), 1) == "");

  // Random graphs: every plan must satisfy I1 to I5, and be the same on a rerun (I6).
  std::mt19937 rng(12345);  // fixed seed, so a failure reproduces
  int hit_bound = 0, total = 2000;
  for (int i = 0; i < total; ++i) {
    Graph rg = random_graph(rng);
    for (int64_t alignment : {1, 8, 64}) {
      Plan p = plan_greedy(rg, alignment);
      std::string msg = check_plan(rg, p, alignment);
      if (!msg.empty()) {
        std::printf("FAIL: random graph %d, alignment %lld: %s\n", i, (long long)alignment,
                    msg.c_str());
        ++failures;
      }
      CHECK(plan_greedy(rg, alignment).offset == p.offset);
      if (alignment == 1 && p.peak == lower_bound(rg, 1))
        ++hit_bound;
    }
  }
  std::printf("%d random graphs: %d reached the lower bound at alignment 1\n", total, hit_bound);

  std::printf(failures ? "%d failure(s)\n" : "all check tests passed\n", failures);
  return failures ? 1 : 0;
}
