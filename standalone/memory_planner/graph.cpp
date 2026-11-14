#include "graph.h"

#include <charconv>
#include <sstream>
#include <unordered_map>

using namespace std;
namespace planner 
{

bool parse_graph(istream &in, Graph &out, string &error) {
  Graph g;
  unordered_map<string, int> index;
  int lineno = 0;

  auto fail = [&](const string &msg) {
    error = "line " + to_string(lineno) + ": " + msg;
    return false;
  };
  auto lookup = [&](const string &name) {
    auto it = index.find(name);
    return it == index.end() ? -1 : it->second;
  };
  auto add_value = [&](const string &name, int64_t size, bool external) {
    index[name] = static_cast<int>(g.values.size());
    g.values.push_back({name, size, external, false});
  };

  string line;
  while (getline(in, line)) {
    ++lineno;
    line = line.substr(0, line.find('#'));
    istringstream words(line);
    vector<string> tok;
    for (string w; words >> w;)
      tok.push_back(w);
    if (tok.empty())
      continue;

    if (tok[0] == "external") {
      if (tok.size() < 2)
        return fail("'external' needs at least one name");
      for (size_t i = 1; i < tok.size(); ++i) {
        if (lookup(tok[i]) >= 0)
          return fail("duplicate name '" + tok[i] + "'");
        add_value(tok[i], 0, true);
      }
    } else if (tok[0] == "output") {
      if (tok.size() != 2)
        return fail("expected: output NAME");
      int v = lookup(tok[1]);
      if (v < 0)
        return fail("unknown value '" + tok[1] + "'");
      if (g.values[v].external)
        return fail("external value '" + tok[1] + "' cannot be an output");
      g.values[v].output = true;
    } else {
      if (tok.size() < 4 || tok[1] != "=" || tok[2] != "op")
        return fail("expected: NAME = op READS... size=N");
      if (lookup(tok[0]) >= 0)
        return fail("duplicate name '" + tok[0] + "'");

      const string &last = tok.back();
      if (last.rfind("size=", 0) != 0)
        return fail("last token must be size=N");
      int64_t size = -1;
      const char *begin = last.data() + 5, *end = last.data() + last.size();
      auto [ptr, ec] = from_chars(begin, end, size);
      if (ec != errc() || ptr != end || size < 0)
        return fail("bad size '" + last.substr(5) + "'");

      Op op;
      for (size_t i = 3; i + 1 < tok.size(); ++i) {
        int v = lookup(tok[i]);
        if (v < 0)
          return fail("'" + tok[i] + "' is read before it is defined");
        op.reads.push_back(v);
      }
      op.result = static_cast<int>(g.values.size());
      add_value(tok[0], size, false);
      g.ops.push_back(op);
    }
  }
  out = std::move(g);
  return true;
}

}  // namespace planner
