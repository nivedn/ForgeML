#include "trace.h"

#include <cctype>
#include <set>

namespace kvcache {

static std::string strip(const std::string &s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a])))
    ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])))
    --b;
  return s.substr(a, b - a);
}

// Parses a non-negative integer that fills the whole of `text`.
static bool parse_int(const std::string &text, int64_t &out) {
  if (text.empty() || text.size() > 18)
    return false;
  int64_t v = 0;
  for (char c : text) {
    if (c < '0' || c > '9')
      return false;
    v = v * 10 + (c - '0');
  }
  out = v;
  return true;
}

bool read_trace(std::istream &in, std::vector<Request> &requests, std::string &error) {
  requests.clear();
  std::set<int64_t> ids;
  std::string raw;
  int line = 0;
  bool header = false;
  while (std::getline(in, raw)) {
    ++line;
    // (a '\r' from a file written on Windows is whitespace: strip() removes it)
    if (!header) {
      if (strip(raw) != kTraceHeader) {
        error = "line " + std::to_string(line) + ": not a trace file: the first line must be '" +
                kTraceHeader + "'";
        return false;
      }
      header = true;
      continue;
    }
    std::string text = strip(raw);
    if (text.empty() || text[0] == '#')
      continue;

    std::vector<std::string> fields;
    size_t start = 0;
    for (;;) {
      size_t comma = text.find(',', start);
      fields.push_back(strip(text.substr(start, comma == std::string::npos ? comma : comma - start)));
      if (comma == std::string::npos)
        break;
      start = comma + 1;
    }
    const std::string where = "line " + std::to_string(line) + ": ";
    if (fields.size() != 4) {
      error = where + "expected 4 fields (id,arrival,prompt,output), found " +
              std::to_string(fields.size());
      return false;
    }
    int64_t v[4];
    static const char *names[4] = {"id", "arrival", "prompt", "output"};
    for (int i = 0; i < 4; ++i)
      if (!parse_int(fields[i], v[i])) {
        error = where + names[i] + " '" + fields[i] + "' is not a non-negative integer";
        return false;
      }
    if (v[2] < 1) {
      error = where + "prompt must be at least 1";
      return false;
    }
    if (v[3] < 1) {
      error = where + "output must be at least 1";
      return false;
    }
    if (!ids.insert(v[0]).second) {
      error = where + "duplicate id " + std::to_string(v[0]);
      return false;
    }
    requests.push_back({v[0], v[1], v[2], v[3]});
  }
  if (!header) {
    error = "line 1: not a trace file: it is empty";
    return false;
  }
  return true;
}

void write_trace(std::ostream &out, const std::vector<Request> &requests) {
  out << kTraceHeader << "\n# id,arrival,prompt,output\n";
  for (const Request &r : requests)
    out << r.id << ',' << r.arrival << ',' << r.prompt << ',' << r.output << '\n';
}

}  // namespace kvcache
