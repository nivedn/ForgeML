#include <cstdio>
#include <fstream>
#include <sstream>

#include "graph.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using planner::Graph;
using planner::parse_graph;

static bool parse(const std::string &text, Graph &g, std::string &err) {
  std::istringstream in(text);
  return parse_graph(in, g, err);
}

// Expects parsing `text` to fail with a message containing `needle`.
static void expect_error(const std::string &text, const std::string &needle) {
  Graph g;
  std::string err;
  CHECK(!parse(text, g, err));
  if (err.find(needle) == std::string::npos) {
    std::printf("FAIL: error \"%s\" lacks \"%s\"\n", err.c_str(), needle.c_str());
    ++failures;
  }
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::printf("usage: graph_test worked_example.graph\n");
    return 2;
  }

  // The worked example from the design note.
  std::ifstream file(argv[1]);
  Graph g;
  std::string err;
  CHECK(file && parse_graph(file, g, err));
  CHECK(g.values.size() == 6);  // input + A..E
  CHECK(g.ops.size() == 5);
  CHECK(g.values[0].name == "input" && g.values[0].external);
  CHECK(g.values[1].name == "A" && g.values[1].size == 400);
  CHECK(g.ops[3].result == 4);  // D
  CHECK((g.ops[3].reads == std::vector<int>{3, 1}));  // reads C, A
  CHECK(g.values[5].name == "E" && g.values[5].output);
  CHECK(!g.values[1].output);

  // Comments, blank lines and zero-size values are fine; an op may read nothing.
  CHECK(parse("# hi\n\nA = op size=0  # trailing comment\n", g, err));
  CHECK(g.ops.size() == 1 && g.ops[0].reads.empty() && g.values[0].size == 0);
  CHECK(parse("", g, err) && g.ops.empty());

  expect_error("A = op size=4\nA = op size=4\n", "line 2: duplicate name 'A'");
  expect_error("external x x\n", "duplicate name 'x'");
  expect_error("A = op B size=4\n", "line 1: 'B' is read before it is defined");
  expect_error("A = op A size=4\n", "read before it is defined");
  expect_error("A = op size=4\noutput Z\n", "unknown value 'Z'");
  expect_error("external x\noutput x\n", "cannot be an output");
  expect_error("A = op size=-4\n", "bad size '-4'");
  expect_error("A = op size=4x\n", "bad size '4x'");
  expect_error("A = op size=\n", "bad size ''");
  expect_error("A = op B\n", "last token must be size=N");
  expect_error("A op size=4\n", "expected: NAME = op");
  expect_error("A = op size=1\nexternal\n", "line 2");
  expect_error("output\n", "expected: output NAME");

  // A failed parse leaves the previous graph untouched.
  CHECK(parse("A = op size=1\n", g, err));
  CHECK(!parse("A = op size=1\nB = op Q size=1\n", g, err));
  CHECK(g.ops.size() == 1);

  std::printf(failures ? "%d failure(s)\n" : "all graph tests passed\n", failures);
  return failures ? 1 : 0;
}
