// The project's logging, C++ side (header only, standard library only, so the standalone libraries and the
// MLIR tools use the same one). The Python side is python/src/forge_importer/log.py; both write
//
//   2026-12-02T09:50:01.123Z INFO  run=3fa91c2e pid=4121 memory-plan: arena planned bytes=12288 buffers=5
//
// Environment (the same variables for both languages):
//   FORGE_LOG       off | error | warn | info | debug | trace   (default warn: a normal run prints nothing)
//   FORGE_LOG_FILE  append to this file instead of writing to stderr
//   FORGE_RUN_ID    names the run; made up when absent
//
//   FORGE_LOG(Info, "memory-plan") << "arena planned bytes=" << arena << " buffers=" << n;
//
// The stream operands are not evaluated when the level is off, so a Debug line in a loop costs one
// comparison. Docs: docs/logging.md.
#pragma once

#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <random>
#include <sstream>
#include <string>

#ifdef _WIN32
#include <process.h>
#define FORGE_LOG_PID _getpid()
#else
#include <unistd.h>
#define FORGE_LOG_PID getpid()
#endif

namespace forge_log {

enum Level { Off = 0, Error, Warn, Info, Debug, Trace };

struct State {
  Level level = Warn;
  std::FILE *out = stderr;
  std::string run;
  std::mutex mutex;
};

inline const char *env(const char *name) {
  const char *v = std::getenv(name);
  return v && *v ? v : nullptr;
}

inline void init(State &st) {
  if (const char *v = env("FORGE_LOG")) {
    std::string n = v;
    for (char &c : n) c = static_cast<char>(std::tolower(c));
    const char *names[] = {"off", "error", "warn", "info", "debug", "trace"};
    bool found = false;
    for (int i = 0; i < 6; ++i)
      if (n == names[i]) { st.level = static_cast<Level>(i); found = true; }
    if (!found)
      std::fprintf(stderr, "forge log: FORGE_LOG='%s' is not one of off, error, warn, info, debug, trace; using warn\n", v);
  }
  if (const char *f = env("FORGE_LOG_FILE")) {
    if (std::FILE *file = std::fopen(f, "a")) st.out = file;
    else std::fprintf(stderr, "forge log: cannot open FORGE_LOG_FILE=%s; logging to stderr\n", f);
  }
  if (const char *r = env("FORGE_RUN_ID")) st.run = r;
  else {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%08x", std::random_device{}());
    st.run = buf;
  }
}

inline State &state() {
  static State s;
  static const bool once = (init(s), true);
  (void)once;
  return s;
}

// A number with a fixed number of decimals, for `seconds=`: streams would print 8.833e-06.
inline std::string fixed(double v, int digits = 4) {
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.*f", digits, v);
  return buf;
}

// The command line after the program name, for the `start` line every tool writes.
inline std::string args(int argc, char **argv) {
  std::string out;
  for (int i = 1; i < argc; ++i) out += std::string(i > 1 ? " " : "") + argv[i];
  return out;
}

inline bool enabled(Level l) { return l <= state().level; }

// One line, written under a lock and flushed, so a crash right after loses nothing and two threads
// (or two processes appending to one file) do not interleave inside a line.
class Line {
public:
  Line(Level l, const char *component) : level_(l), component_(component) {}
  Line(const Line &) = delete;
  ~Line() {
    using namespace std::chrono;
    auto now = system_clock::now();
    auto ms = duration_cast<milliseconds>(now.time_since_epoch()).count();
    std::time_t sec = static_cast<std::time_t>(ms / 1000);
    std::tm tm{};
    gmtime_r(&sec, &tm);
    char stamp[32];
    std::strftime(stamp, sizeof stamp, "%Y-%m-%dT%H:%M:%S", &tm);
    static const char *names[] = {"OFF", "ERROR", "WARN", "INFO", "DEBUG", "TRACE"};
    State &s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    std::fprintf(s.out, "%s.%03dZ %-5s run=%s pid=%d %s: %s\n", stamp, static_cast<int>(ms % 1000),
                 names[level_], s.run.c_str(), static_cast<int>(FORGE_LOG_PID), component_, text_.str().c_str());
    std::fflush(s.out);
  }
  template <class T> Line &operator<<(const T &v) {
    text_ << v;
    return *this;
  }

private:
  Level level_;
  const char *component_;
  std::ostringstream text_;
};

} // namespace forge_log

// The `if (...) ; else` shape makes the macro safe in an unbraced if/else and skips the operands when off.
#define FORGE_LOG(lvl, component)                                                                      \
  if (!::forge_log::enabled(::forge_log::lvl)) ;                                                       \
  else ::forge_log::Line(::forge_log::lvl, component)
