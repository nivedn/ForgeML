#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "trace.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using namespace kvcache;

static bool same(const Request &a, const Request &b) {
  return a.id == b.id && a.arrival == b.arrival && a.prompt == b.prompt && a.output == b.output;
}

static std::string error_of(const std::string &text) {
  std::istringstream in(text);
  std::vector<Request> r;
  std::string error;
  return read_trace(in, r, error) ? "" : error;
}

static void test_a_trace_survives_writing_and_reading() {
  std::vector<Request> reqs = {{0, 0, 5, 9}, {7, 12, 100, 1}, {3, 12, 1, 2000}};
  std::ostringstream out;
  write_trace(out, reqs);
  CHECK(out.str() == std::string(kTraceHeader) + "\n# id,arrival,prompt,output\n0,0,5,9\n7,12,100,1\n3,12,1,2000\n");
  std::istringstream in(out.str());
  std::vector<Request> back;
  std::string error;
  CHECK(read_trace(in, back, error) && error.empty() && back.size() == 3);
  for (size_t i = 0; i < back.size() && i < reqs.size(); ++i)
    CHECK(same(back[i], reqs[i]));
}

static void test_comments_blanks_spaces_and_windows_line_ends() {
  std::istringstream in(std::string(kTraceHeader) +
                        "\r\n# a note\r\n\r\n  7 , 3 ,10, 20\r\n2,0,007,8\n   \n# another\n");
  std::vector<Request> r;
  std::string error;
  CHECK(read_trace(in, r, error) && r.size() == 2);
  CHECK(same(r[0], {7, 3, 10, 20}) && same(r[1], {2, 0, 7, 8}));
}

static void test_the_messages_name_the_line_and_the_problem() {
  const std::string h = kTraceHeader;
  CHECK(error_of("") == "line 1: not a trace file: it is empty");
  CHECK(error_of("0,0,1,1\n").rfind("line 1: not a trace file: the first line must be", 0) == 0);
  CHECK(error_of(h + "x\n").rfind("line 1: not a trace file", 0) == 0);
  CHECK(error_of(h + "\n0,0,1\n") == "line 2: expected 4 fields (id,arrival,prompt,output), found 3");
  CHECK(error_of(h + "\n\n0,0,1,1\nx,0,1,1\n") == "line 4: id 'x' is not a non-negative integer");
  CHECK(error_of(h + "\n0,-1,1,1\n") == "line 2: arrival '-1' is not a non-negative integer");
  CHECK(error_of(h + "\n0,0,1,+2\n") == "line 2: output '+2' is not a non-negative integer");
  CHECK(error_of(h + "\n0,0,1,99999999999999999999\n").find("is not a non-negative integer") != std::string::npos);
  CHECK(error_of(h + "\n0,0,0,5\n") == "line 2: prompt must be at least 1");
  CHECK(error_of(h + "\n0,0,5,0\n") == "line 2: output must be at least 1");
  CHECK(error_of(h + "\n0,0,1,1\n# fine\n0,2,3,4\n") == "line 4: duplicate id 0");
  CHECK(error_of(h + "\n0,0,1,1\n1,0,1,1\n").empty());  // and a good one is accepted
}

static void test_non_ascii_digits_are_not_digits() {
  // U+0663 (an Arabic-Indic three) is a digit to some parsers, not to this format
  CHECK(error_of(std::string(kTraceHeader) + "\n0,0,\xd9\xa3,1\n") ==
        "line 2: prompt '\xd9\xa3' is not a non-negative integer");
}

int main() {
  test_a_trace_survives_writing_and_reading();
  test_comments_blanks_spaces_and_windows_line_ends();
  test_the_messages_name_the_line_and_the_problem();
  test_non_ascii_digits_are_not_digits();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("trace_test: all passed\n");
  return 0;
}
