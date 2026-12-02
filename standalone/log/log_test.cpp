// The header's contract: the line format, the levels, the file, the run id, and that the operands of a
// disabled line are not evaluated. The environment is set before the first line, as a tool's would be.
#include "log/forge_log.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                                                    \
  do {                                                                                                 \
    if (!(cond)) {                                                                                     \
      std::fprintf(stderr, "log_test: line %d: %s\n", __LINE__, #cond);                                \
      ++failures;                                                                                      \
    }                                                                                                  \
  } while (0)

int main() {
  const std::string path = "log_test.out";
  std::remove(path.c_str());
  setenv("FORGE_LOG", "info", 1);
  setenv("FORGE_LOG_FILE", path.c_str(), 1);
  setenv("FORGE_RUN_ID", "t3st", 1);

  int evaluated = 0;
  FORGE_LOG(Debug, "unit") << "off " << ++evaluated; // below info: dropped, and not evaluated
  FORGE_LOG(Info, "unit") << "hello bytes=" << 42 << " ok=" << true;
  FORGE_LOG(Warn, "unit") << "careful";
  FORGE_LOG(Error, "other") << "broken " << forge_log::fixed(0.5, 3);
  if (evaluated == 0) FORGE_LOG(Trace, "unit") << "off"; // an unbraced if/else around the macro is safe
  else FORGE_LOG(Error, "unit") << "not reached";
  CHECK(evaluated == 0);

  std::ifstream in(path);
  std::vector<std::string> lines;
  for (std::string l; std::getline(in, l);) lines.push_back(l);
  CHECK(lines.size() == 3);
  if (lines.size() == 3) {
    // timestamp, level (padded to 5), run id, pid, component: message
    std::regex shape(R"(^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z (INFO |WARN |ERROR|DEBUG|TRACE) run=t3st pid=\d+ [a-z-]+: .+$)");
    for (const std::string &l : lines) CHECK(std::regex_match(l, shape));
    CHECK(lines[0].find(" INFO  run=t3st") != std::string::npos);
    CHECK(lines[0].find("unit: hello bytes=42 ok=1") != std::string::npos);
    CHECK(lines[1].find(" WARN  run=t3st") != std::string::npos);
    CHECK(lines[2].find("other: broken 0.500") != std::string::npos);
  }
  std::remove(path.c_str());
  if (failures) return 1;
  std::puts("log_test: ok");
  return 0;
}
