// kv_trace: replays a script of allocator operations from stdin and prints the state after each.
//
//   init N B [WATERMARK]       a new allocator of N blocks of B slots
//   admit SEQ TOKENS           append SEQ              fork PARENT CHILD        release SEQ
//
// `append` first prints "appended A C": the block newly taken (or -1) and the block it was copied
// from (or -1), which is what a caller that owns the KV data needs for copy on write.
//
//   can_admit TOKENS RESERVE   cost SEQ                (queries: print "value V")
//
// Every command prints one block ending with a line "--". A mutation prints the whole state:
//
//   free 5 3 2           the free stack, bottom first
//   ref 1 1 0 ...        every block's reference count
//   seq 7 tokens 6 table 0 1     one line per sequence, sorted by id
//
// It exists so that the Python reference model of the design (python/tests/kv_reference.py) and
// this allocator can be run on the same operations and compared step for step.

#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "block_allocator.h"
#include "log/forge_log.h"

using namespace kvcache;

static void print_state(const BlockAllocator &a) {
  std::printf("free");
  for (BlockId b : a.free_stack())
    std::printf(" %d", b);
  std::printf("\nref");
  for (int b = 0; b < a.num_blocks(); ++b)
    std::printf(" %d", a.ref(b));
  std::printf("\n");
  for (SeqId s : a.sequences()) {
    std::printf("seq %lld tokens %lld table", static_cast<long long>(s),
                static_cast<long long>(a.tokens(s)));
    for (BlockId b : a.table(s))
      std::printf(" %d", b);
    std::printf("\n");
  }
  std::printf("--\n");
}

int main() {
  FORGE_LOG(Info, "kv_trace") << "start (commands on stdin)";
  std::unique_ptr<BlockAllocator> a;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string cmd;
    if (!(in >> cmd))
      continue;
    long long x = 0, y = 0, z = 0;
    if (cmd == "init") {
      in >> x >> y;
      z = 0;
      in >> z;
      a = std::make_unique<BlockAllocator>(static_cast<int>(x), static_cast<int>(y),
                                           static_cast<int>(z));
      print_state(*a);
      continue;
    }
    if (!a) {
      std::fprintf(stderr, "kv_trace: %s before init\n", cmd.c_str());
      return 2;
    }
    if (cmd == "admit") {
      in >> x >> y;
      a->admit(x, y);
    } else if (cmd == "append") {
      in >> x;
      AppendResult r = a->append(x);
      std::printf("appended %d %d\n", r.allocated, r.copied_from);
    } else if (cmd == "fork") {
      in >> x >> y;
      a->fork(x, y);
    } else if (cmd == "release") {
      in >> x;
      a->release(x);
    } else if (cmd == "can_admit") {
      in >> x >> y;
      std::printf("value %d\n--\n", a->can_admit(x, static_cast<int>(y)) ? 1 : 0);
      continue;
    } else if (cmd == "cost") {
      in >> x;
      std::printf("value %d\n--\n", a->append_cost(x));
      continue;
    } else {
      std::fprintf(stderr, "kv_trace: unknown command '%s'\n", cmd.c_str());
      return 2;
    }
    std::string bad = a->check();
    if (!bad.empty()) {
      FORGE_LOG(Error, "kv_trace") << "invariant violated after '" << line << "'";
      std::fprintf(stderr, "kv_trace: invariant violated after '%s': %s\n", line.c_str(),
                   bad.c_str());
      return 3;
    }
    print_state(*a);
  }
  return 0;
}
