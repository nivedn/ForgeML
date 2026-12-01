#pragma once

// The trace file of the KV-cache simulator (docs/kv-cache-design.md, T41): the workload, one
// request per line. The simulator draws no random numbers; the trace carries all of them.
//
//   # forge-kv-trace v1            the first line, exactly (anything else is not a trace)
//   # any other comment            lines starting with # are ignored, blank lines too
//   id,arrival,prompt,output       one request per line: four integers, commas, optional spaces
//
//   id       >= 0, unique
//   arrival  >= 0, the step the request arrives at
//   prompt   >= 1, the prompt length in tokens
//   output   >= 1, the number of tokens it generates
//
// Requests may be in any order; the simulator orders them by (arrival, id).

#include <istream>
#include <ostream>
#include <string>
#include <vector>

#include "scheduler.h"

namespace kvcache {

inline constexpr const char *kTraceHeader = "# forge-kv-trace v1";

// Reads a trace. Returns false and sets `error` ("line N: ...") on the first problem.
bool read_trace(std::istream &in, std::vector<Request> &requests, std::string &error);

// Writes the header, then one line per request.
void write_trace(std::ostream &out, const std::vector<Request> &requests);

}  // namespace kvcache
