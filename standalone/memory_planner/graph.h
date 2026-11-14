#pragma once

#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace planner {

struct Value {
  std::string name;
  int64_t size = 0;       // bytes; 0 for external values
  bool external = false;  // input or weight: owned by the caller, not planned
  bool output = false;    // kept alive to the end of the program
};

struct Op {
  int result;              // index into Graph::values
  std::vector<int> reads;  // indices into Graph::values
};

// ops[i] runs at time i, so the order is already topological.
struct Graph {
  std::vector<Value> values;
  std::vector<Op> ops;
};

// Parses the toy-graph text format. On failure returns false and sets
// `error` to "line N: message"; `out` is left untouched.
bool parse_graph(std::istream &in, Graph &out, std::string &error);

}  // namespace planner
