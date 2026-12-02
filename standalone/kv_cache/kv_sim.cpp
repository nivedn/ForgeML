// kv_sim: runs a workload trace through the KV-cache allocator and scheduler of the design
// (docs/kv-cache-design.md) and reports what happened.
//
//   kv_sim --trace FILE [options]
//
//   --trace FILE            the workload (format: trace.h; "-" reads standard input)
//   --allocator NAME        paged (default); contiguous-{max,pow2,oracle} (first fit); buddy-{max,pow2,oracle}
//   --capacity-tokens N     the memory, in token slots (default 15728: OPT-13B on an A100 40GB)
//   --block-size B          paged only: slots per block (default 16); must divide the capacity
//   --watermark W|default   paged only: blocks kept free by admission (default: "default", 4%)
//   --max-len M             the longest sequence the model allows (default 2048)
//   --phi P                 prompt-phase tokens that cost one decode iteration; 0: free (default)
//   --steps FILE            also write one CSV row per step to FILE
//   --requests FILE         also write one CSV row per request: id,arrival,prompt,output,
//                           first_admit,finish,preemptions,rejected (steps; -1: never)
//   --json                  print the summary as JSON instead of text
//   --check                 verify the allocator's invariants after every step (slower)
//
// Exit status: 0 on success, 1 for a bad trace file, 2 for a bad option.
//
// The simulator is deterministic and draws no random numbers: the same trace and options always
// give the same output. Randomness lives in the workload generator that wrote the trace
// (python: forge-kv-workload).

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "buddy_allocator.h"
#include "contiguous_allocator.h"
#include "scheduler.h"
#include "trace.h"
#include "log/forge_log.h"

using namespace kvcache;

static int usage_error(const std::string &message) {
  std::fprintf(stderr, "kv_sim: %s\n", message.c_str());
  FORGE_LOG(Error, "kv_sim") << message;
  return 2;
}

static bool parse_int(const char *text, int64_t &out) {
  char *end = nullptr;
  long long v = std::strtoll(text, &end, 10);
  if (end == text || *end != '\0')
    return false;
  out = v;
  return true;
}

static std::string json_string(const std::string &s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\')
      out += '\\';
    out += c;
  }
  return out + "\"";
}

static std::string json_number(const std::optional<double> &v) {
  if (!v)
    return "null";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.12g", *v);
  return buf;
}

int main(int argc, char **argv) {
  FORGE_LOG(Info, "kv_sim") << "start argv=" << forge_log::args(argc, argv);
  std::string trace_path, allocator_name = "paged", steps_path, requests_path,
      watermark_text = "default";
  int64_t capacity = 15728, block_size = 16, max_len = 2048, phi = 0;
  bool json = false, check = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto value = [&](const char *name) -> const char * {
      if (i + 1 >= argc) {
        usage_error(std::string(name) + " needs a value");
        return nullptr;
      }
      return argv[++i];
    };
    const char *v = nullptr;
    if (arg == "--json") {
      json = true;
    } else if (arg == "--check") {
      check = true;
    } else if (arg == "--trace" || arg == "--allocator" || arg == "--steps" || arg == "--requests" ||
               arg == "--watermark" ||
               arg == "--capacity-tokens" || arg == "--block-size" || arg == "--max-len" ||
               arg == "--phi") {
      if (!(v = value(arg.c_str())))
        return 2;
      if (arg == "--trace") trace_path = v;
      else if (arg == "--allocator") allocator_name = v;
      else if (arg == "--steps") steps_path = v;
      else if (arg == "--requests") requests_path = v;
      else if (arg == "--watermark") watermark_text = v;
      else {
        int64_t n;
        if (!parse_int(v, n))
          return usage_error(arg + " needs an integer, got '" + v + "'");
        (arg == "--capacity-tokens" ? capacity : arg == "--block-size" ? block_size
         : arg == "--max-len" ? max_len : phi) = n;
      }
    } else {
      return usage_error("unknown option '" + arg + "'");
    }
  }
  if (trace_path.empty())
    return usage_error("--trace is required");
  if (capacity < 1 || block_size < 1 || max_len < 1 || phi < 0)
    return usage_error("capacity, block size and max length must be positive, phi not negative");

  // the allocator, built first: a bad option is reported before any file is touched
  std::unique_ptr<KvAllocator> alloc;
  int64_t watermark = 0;
  if (allocator_name == "paged") {
    if (capacity % block_size != 0)
      return usage_error("the block size " + std::to_string(block_size) +
                         " must divide the capacity " + std::to_string(capacity));
    int blocks = static_cast<int>(capacity / block_size);
    if (watermark_text == "default") {
      watermark = default_watermark_blocks(blocks);
    } else if (!parse_int(watermark_text.c_str(), watermark) || watermark < 0) {
      return usage_error("--watermark needs 'default' or a non-negative integer");
    }
    alloc = std::make_unique<PagedKvAllocator>(blocks, static_cast<int>(block_size),
                                               static_cast<int>(watermark));
  } else if (allocator_name.rfind("contiguous-", 0) == 0 || allocator_name.rfind("buddy-", 0) == 0) {
    const bool buddy = allocator_name[0] == 'b';
    std::string policy = allocator_name.substr(buddy ? 6 : 11);
    if (policy != "max" && policy != "pow2" && policy != "oracle")
      return usage_error("unknown allocator '" + allocator_name + "'");
    if (max_len > capacity)
      return usage_error("--max-len " + std::to_string(max_len) + " is over the capacity " +
                         std::to_string(capacity) + ": a longest sequence must fit the memory");
    Reservation r = policy == "max" ? Reservation::Max : policy == "pow2" ? Reservation::Pow2
                                                                          : Reservation::Oracle;
    if (buddy) {
      int64_t chunk = 1;
      while (chunk * 2 <= capacity)
        chunk *= 2;
      int64_t rounded = 1;
      while (rounded < max_len)
        rounded *= 2;
      if (rounded > chunk)
        return usage_error("--max-len " + std::to_string(max_len) + " rounds up to " +
                           std::to_string(rounded) + ", over the largest buddy chunk " +
                           std::to_string(chunk) + ": it must fit");
      alloc = std::make_unique<BuddyAllocator>(capacity, r, max_len);
    } else {
      alloc = std::make_unique<ContiguousAllocator>(capacity, r, max_len);
    }
  } else {
    return usage_error("unknown allocator '" + allocator_name +
                       "' (paged, contiguous-{max,pow2,oracle}, buddy-{max,pow2,oracle})");
  }

  // the workload
  std::vector<Request> requests;
  std::string error;
  {
    std::ifstream file;
    std::istream *in = &std::cin;
    if (trace_path != "-") {
      file.open(trace_path);
      if (!file) {
        std::fprintf(stderr, "kv_sim: cannot open %s\n", trace_path.c_str());
        FORGE_LOG(Error, "kv_sim") << "cannot open " << trace_path;
        return 1;
      }
      in = &file;
    }
    if (!read_trace(*in, requests, error)) {
      std::fprintf(stderr, "kv_sim: %s:%s\n", trace_path.c_str(), (" " + error).c_str());
      FORGE_LOG(Error, "kv_sim") << trace_path << ": " << error;
      return 1;
    }
  }

  SimResult res = simulate(*alloc, requests, max_len, check);

  if (!steps_path.empty()) {
    std::ofstream out(steps_path);
    if (!out) {
      std::fprintf(stderr, "kv_sim: cannot write %s\n", steps_path.c_str());
      return 1;
    }
    out << "step,batch,filled,reserved,internal,unallocated,external,saturated,prefill,events\n";
    for (const StepRecord &s : res.records) {
      std::string events;
      for (const std::string &e : s.events)
        events += (events.empty() ? "" : ";") + e;
      out << s.step << ',' << s.batch << ',' << s.filled << ',' << s.reserved << ',' << s.internal
          << ',' << s.unallocated << ',' << s.external << ',' << (s.saturated ? 1 : 0) << ','
          << s.prefill << ',' << (events.empty() ? "-" : events) << '\n';
    }
  }

  if (!requests_path.empty()) {
    std::ofstream out(requests_path);
    if (!out) {
      std::fprintf(stderr, "kv_sim: cannot write %s\n", requests_path.c_str());
      return 1;
    }
    out << "id,arrival,prompt,output,first_admit,finish,preemptions,rejected\n";
    for (const RequestOutcome &o : res.outcomes)
      out << o.id << ',' << o.arrival << ',' << o.prompt << ',' << o.output << ',' << o.first_admit
          << ',' << o.finish << ',' << o.preemptions << ',' << (o.rejected ? 1 : 0) << '\n';
  }

  // The stranded slots as a share of the memory, over the saturated steps.
  std::optional<double> stranded;
  {
    int64_t n = 0, total = 0;
    for (const StepRecord &r : res.records)
      if (r.saturated) {
        ++n;
        total += r.external;
      }
    if (n)
      stranded = static_cast<double>(total) / n / static_cast<double>(capacity);
  }
  auto shares = res.shares(true);
  const int64_t blocks_total = allocator_name == "paged" ? capacity / block_size : 0;

  if (json) {
    std::printf("{\"allocator\": %s, \"capacity_tokens\": %lld, \"block_size\": %lld, "
                "\"blocks\": %lld, \"watermark_blocks\": %lld, \"max_len\": %lld, \"phi\": %lld, "
                "\"requests\": %zu, \"steps\": %lld, \"finished\": %lld, \"rejected\": %lld, "
                "\"preemptions\": %lld, \"recomputed_tokens\": %lld, \"tokens_generated\": %lld, "
                "\"elapsed\": %s, \"throughput\": %s, \"mean_batch_saturated\": %s, "
                "\"mean_batch_all\": %s, \"normalized_latency_mean\": %s, "
                "\"normalized_latency_p95\": %s, \"unfilled_per_sequence_saturated\": %s, ",
                json_string(allocator_name).c_str(), (long long)capacity,
                (long long)(allocator_name == "paged" ? block_size : 0), (long long)blocks_total,
                (long long)watermark, (long long)max_len, (long long)phi, requests.size(),
                (long long)res.steps, (long long)res.finished, (long long)res.rejected,
                (long long)res.preemptions, (long long)res.recomputed,
                (long long)res.tokens_generated, json_number(res.elapsed(phi)).c_str(),
                res.steps ? json_number(res.throughput(phi)).c_str() : "null",
                json_number(res.mean_batch(true)).c_str(), json_number(res.mean_batch(false)).c_str(),
                json_number(res.mean_normalized_latency(phi)).c_str(),
                json_number(res.normalized_latency_percentile(0.95, phi)).c_str(),
                json_number(res.mean_unfilled_per_sequence(true)).c_str());
    if (shares)
      std::printf("\"shares_saturated\": {\"token_states\": %s, \"reservation\": %s, "
                  "\"internal_fragmentation\": %s, \"unallocated\": %s}, ",
                  json_number(shares->token_states).c_str(), json_number(shares->reservation).c_str(),
                  json_number(shares->internal).c_str(), json_number(shares->unallocated).c_str());
    else
      std::printf("\"shares_saturated\": null, ");
    std::printf("\"stranded_share_saturated\": %s, \"error\": %s}\n", json_number(stranded).c_str(),
                res.error.empty() ? "null" : json_string(res.error).c_str());
  } else {
    std::printf("allocator            %s\n", allocator_name.c_str());
    std::printf("memory               %lld token slots", (long long)capacity);
    if (allocator_name == "paged")
      std::printf(" = %lld blocks of %lld, watermark %lld blocks", (long long)blocks_total,
                  (long long)block_size, (long long)watermark);
    std::printf("\nrequests             %zu (%lld finished, %lld rejected)\n", requests.size(),
                (long long)res.finished, (long long)res.rejected);
    std::printf("steps                %lld\n", (long long)res.steps);
    std::printf("preemptions          %lld (%lld tokens recomputed)\n", (long long)res.preemptions,
                (long long)res.recomputed);
    std::printf("tokens generated     %lld\n", (long long)res.tokens_generated);
    if (res.steps) {
      std::printf("throughput           %.4g tokens per decode iteration", res.throughput(phi));
      std::printf(phi > 0 ? " (phi = %lld)\n" : " (prefill free)\n", (long long)phi);
    }
    if (auto l = res.mean_normalized_latency(phi))
      std::printf("normalized latency  %.4g mean, %.4g p95 (decode iterations per output token)\n", *l,
                  *res.normalized_latency_percentile(0.95, phi));
    if (auto b = res.mean_batch(true))
      std::printf("mean batch           %.4g (over the saturated steps)\n", *b);
    else
      std::printf("mean batch           - (no step was saturated: the workload is too small to fill the memory)\n");
    if (shares) {
      std::printf("memory, saturated    token states %.1f%%, reservation %.1f%%, internal %.1f%%, "
                  "unallocated %.1f%%",
                  100 * shares->token_states, 100 * shares->reservation, 100 * shares->internal,
                  100 * shares->unallocated);
      std::printf(", stranded %.1f%%\n", 100 * stranded.value_or(0.0));
    }
    if (!res.error.empty())
      std::printf("error                %s\n", res.error.c_str());
  }
  return res.error.empty() ? 0 : 1;
}
