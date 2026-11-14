#include <cstdio>
#include <fstream>
#include <sstream>

#include "plan.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using namespace planner;
using Offsets = std::vector<int64_t>;

static Plan plan_text(const std::string &text, int64_t alignment) {
  std::istringstream in(text);
  Graph g;
  std::string err;
  if (!parse_graph(in, g, err)) {
    std::printf("FAIL: bad test graph: %s\n", err.c_str());
    ++failures;
    return {};
  }
  return plan_greedy(g, alignment);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::printf("usage: plan_test worked_example.graph\n");
    return 2;
  }

  // The worked example, alignment 1: A0 B400 C800 D400 E0, peak 900.
  std::ifstream file(argv[1]);
  Graph g;
  std::string err;
  CHECK(file && parse_graph(file, g, err));
  Plan p = plan_greedy(g, 1);
  CHECK((p.offset == Offsets{0, 0, 400, 800, 400, 0}));  // input, A, B, C, D, E
  CHECK(p.peak == 900);

  // Linear scan on the same graph: A0 B400 C600 D700 E0, peak 1100. B's hole
  // (400..600) is too small for D, so D goes past the end.
  p = plan_linear_scan(g, 1);
  CHECK((p.offset == Offsets{0, 0, 400, 600, 700, 0}));
  CHECK(p.peak == 1100);

  // Same graph at alignment 64: sizes round up to 448, 256, 128, 448, 128.
  p = plan_greedy(g, 64);
  CHECK((p.offset == Offsets{0, 0, 448, 896, 448, 0}));
  CHECK(p.peak == 1024);

  // A and B overlap (B reads A), so they stack; C overlaps neither and reuses offset 0.
  p = plan_text("A = op size=8\nB = op A size=8\nC = op size=8\noutput C\n", 1);
  CHECK((p.offset == Offsets{0, 8, 0}) && p.peak == 16);

  // Alignment rounds sizes up: two live 1-byte values take 64 bytes each.
  p = plan_text("A = op size=1\nB = op A size=1\n", 64);
  CHECK((p.offset == Offsets{0, 64}) && p.peak == 128);

  // Zero-size values are skipped and do not move anything.
  p = plan_text("A = op size=0\nB = op A size=4\n", 1);
  CHECK((p.offset == Offsets{0, 0}) && p.peak == 4);

  // Equal sizes tie-break on the earlier def: A gets 0, B 4, C 8, on every run.
  const char *tie = "A = op size=4\nB = op size=4\nC = op A B size=4\n";
  p = plan_text(tie, 1);
  CHECK((p.offset == Offsets{0, 4, 8}) && p.peak == 12);
  CHECK(plan_text(tie, 1).offset == p.offset);

  // Nothing to plan.
  CHECK(plan_text("", 64).peak == 0);
  CHECK(plan_text("external x\n", 64).peak == 0);

  std::printf(failures ? "%d failure(s)\n" : "all plan tests passed\n", failures);
  return failures ? 1 : 0;
}
