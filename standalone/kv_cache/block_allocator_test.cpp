#include <csignal>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "block_allocator.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using namespace kvcache;
using Blocks = std::vector<BlockId>;

// Runs `fn` in a child process and reports whether it aborted: a precondition violation does.
static bool aborts(const std::function<void()> &fn) {
  pid_t pid = fork();
  if (pid == 0) {
    std::freopen("/dev/null", "w", stderr);  // the message is expected: keep the log clean
    fn();
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void test_the_free_stack_hands_out_block_0_first_and_takes_blocks_back_in_order() {
  BlockAllocator a(4, 4);
  CHECK(a.free_stack() == Blocks({3, 2, 1, 0}));
  a.admit(7, 5);  // two blocks
  CHECK(a.table(7) == Blocks({0, 1}));
  CHECK(a.free_stack() == Blocks({3, 2}));
  a.release(7);
  CHECK(a.free_stack() == Blocks({3, 2, 0, 1}));  // released in table order, the last on top
  CHECK(a.ref(0) == 0 && a.ref(1) == 0);
  CHECK(a.check().empty());
}

static void test_a_block_is_taken_only_when_the_last_one_is_full() {
  BlockAllocator a(4, 4);
  a.admit(1, 3);
  CHECK(a.append_cost(1) == 0);  // 3 of 4 slots used
  AppendResult r = a.append(1);  // fills the block
  CHECK(r.allocated == -1 && r.copied_from == -1 && a.table(1).size() == 1);
  CHECK(a.append_cost(1) == 1);
  r = a.append(1);  // opens a second block
  CHECK(r.allocated == 1 && r.copied_from == -1);
  CHECK(a.table(1) == Blocks({0, 1}) && a.tokens(1) == 5);
  CHECK(a.check().empty());
}

static void test_fork_shares_blocks_and_writing_to_a_shared_block_copies_it() {
  BlockAllocator a(8, 4);
  a.admit(1, 6);  // blocks 0 and 1; block 1 holds 2 of 4
  a.fork(1, 2);
  CHECK(a.table(2) == a.table(1));
  CHECK(a.ref(0) == 2 && a.ref(1) == 2 && a.blocks_free() == 6);  // nothing was allocated
  CHECK(a.append_cost(2) == 1);                                  // the shared last block is copied

  AppendResult r = a.append(2);
  CHECK(r.copied_from == 1 && r.allocated == 2);  // the caller copies block 1 into block 2
  CHECK(a.table(2) == Blocks({0, 2}) && a.table(1) == Blocks({0, 1}));
  CHECK(a.ref(1) == 1 && a.ref(2) == 1 && a.ref(0) == 2);  // the full first block stays shared

  CHECK(a.append_cost(1) == 0);  // the parent now owns its last block: no copy
  r = a.append(1);
  CHECK(r.allocated == -1 && r.copied_from == -1 && a.blocks_free() == 5);

  a.release(2);
  a.release(1);
  CHECK(a.blocks_free() == 8 && a.check().empty());
  for (int b = 0; b < 8; ++b)
    CHECK(a.ref(b) == 0);
}

static void test_a_fork_with_a_full_last_block_needs_a_new_block_not_a_copy() {
  BlockAllocator a(8, 4);
  a.admit(1, 4);  // exactly one full block
  a.fork(1, 2);
  AppendResult r = a.append(2);
  CHECK(r.copied_from == -1 && r.allocated != -1);  // the shared block is only read
  CHECK(a.table(2).size() == 2 && a.table(2)[0] == a.table(1)[0] && a.ref(a.table(1)[0]) == 2);
}

static void test_admission_asks_the_watermark_and_the_reserve() {
  BlockAllocator a(10, 4, /*watermark*/ 2);
  CHECK(a.can_admit(32));       // 8 blocks: 10 free - 2 watermark
  CHECK(!a.can_admit(33));      // 9 blocks
  CHECK(!a.can_admit(32, 1));   // the running sequences need one: 7 left
  CHECK(a.can_admit(28, 1));    // 7 blocks
  a.admit(1, 8);                // admit() itself does not check the watermark
  CHECK(a.blocks_free() == 8);
}

static void test_the_longest_admissible_sequence_is_the_pool_less_the_watermark() {
  CHECK(BlockAllocator(10, 4, 0).max_admissible() == 40);
  CHECK(BlockAllocator(10, 4, 3).max_admissible() == 28);
  CHECK(BlockAllocator(10, 4, 10).max_admissible() == 0);
  CHECK(BlockAllocator(10, 4, 99).max_admissible() == 0);
  CHECK(BlockAllocator(10, 4, 3).watermark_blocks() == 3);
}

static void test_accounting() {
  BlockAllocator a(6, 4);
  a.admit(1, 5);
  CHECK(a.allocated(1) == 8 && a.tokens(1) == 5);
  CHECK(a.free_slots() == 16 && a.largest_free() == 16);  // fixed-size blocks strand nothing
  CHECK(a.capacity() == 24 && a.blocks_needed(0) == 0 && a.blocks_needed(1) == 1);
  CHECK(a.blocks_needed(4) == 1 && a.blocks_needed(5) == 2);
  CHECK((a.sequences() == std::vector<SeqId>{1}));
}

static void test_violating_a_precondition_aborts() {
  CHECK(aborts([] { BlockAllocator(0, 4); }));
  CHECK(aborts([] { BlockAllocator(4, 0); }));
  CHECK(aborts([] { BlockAllocator a(4, 4); a.admit(1, 0); }));             // no tokens
  CHECK(aborts([] { BlockAllocator a(4, 4); a.admit(1, 4); a.admit(1, 4); }));  // exists
  CHECK(aborts([] { BlockAllocator a(2, 4); a.admit(1, 9); }));            // 3 blocks, 2 free
  CHECK(aborts([] { BlockAllocator a(4, 4); a.append(1); }));              // no such sequence
  CHECK(aborts([] { BlockAllocator a(4, 4); a.release(1); }));
  CHECK(aborts([] { BlockAllocator a(4, 4); a.admit(1, 4); a.fork(2, 3); }));
  CHECK(aborts([] { BlockAllocator a(4, 4); a.admit(1, 4); a.fork(1, 1); }));
  CHECK(aborts([] {  // the last block is full and nothing is free
    BlockAllocator a(1, 4);
    a.admit(1, 4);
    a.append(1);
  }));
  CHECK(!aborts([] { BlockAllocator a(1, 4); a.admit(1, 3); a.append(1); }));  // control: fits
}

// A random stream of valid operations. After every one the invariants must hold, and the token
// counts must match an independent count.
static void test_random_operations_keep_the_invariants() {
  for (int seed = 0; seed < 40; ++seed) {
    std::mt19937 rng(seed);
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    int block_size = pick(1, 6);
    BlockAllocator a(pick(4, 20), block_size);
    std::map<SeqId, int64_t> tokens;  // the independent count
    SeqId next = 0;
    for (int step = 0; step < 400; ++step) {
      std::vector<SeqId> live = a.sequences();
      int op = pick(0, 9);
      if (op < 3 || live.empty()) {
        int64_t t = pick(1, 3 * block_size);
        if (a.blocks_needed(t) <= a.blocks_free()) {
          a.admit(next, t);
          tokens[next++] = t;
        }
      } else if (op < 6) {
        SeqId s = live[pick(0, static_cast<int>(live.size()) - 1)];
        if (a.append_cost(s) <= a.blocks_free()) {
          a.append(s);
          ++tokens[s];
        }
      } else if (op < 7) {
        SeqId p = live[pick(0, static_cast<int>(live.size()) - 1)];
        a.fork(p, next);
        tokens[next++] = tokens[p];
      } else {
        SeqId s = live[pick(0, static_cast<int>(live.size()) - 1)];
        a.release(s);
        tokens.erase(s);
      }
      std::string bad = a.check();
      if (!bad.empty()) {
        std::printf("FAIL seed %d step %d: %s\n", seed, step, bad.c_str());
        ++failures;
        return;
      }
      for (const auto &kv : tokens)
        CHECK(a.tokens(kv.first) == kv.second);
      CHECK(a.sequences().size() == tokens.size());
    }
    for (SeqId s : a.sequences())  // I6: releasing everything frees everything
      a.release(s);
    CHECK(a.blocks_free() == a.num_blocks() && a.check().empty());
    for (int b = 0; b < a.num_blocks(); ++b)
      CHECK(a.ref(b) == 0);
  }
}

// Reaches into the allocator so the tests can damage it: check() must be able to say "wrong".
namespace kvcache {
struct BlockAllocatorTestAccess {
  static std::vector<int> &ref(BlockAllocator &a) { return a.ref_; }
  static std::vector<BlockId> &free(BlockAllocator &a) { return a.free_; }
  static std::vector<BlockId> &table(BlockAllocator &a, SeqId s) { return a.seqs_.at(s).table; }
  static int64_t &tokens(BlockAllocator &a, SeqId s) { return a.seqs_.at(s).tokens; }
};
}  // namespace kvcache
using Access = kvcache::BlockAllocatorTestAccess;

// A healthy allocator with a shared block: two sequences, one forked, one block free-listed.
static BlockAllocator healthy() {
  BlockAllocator a(6, 4);
  a.admit(1, 6);  // blocks 0, 1
  a.fork(1, 2);   // shares them
  a.admit(3, 3);  // block 2
  return a;
}

static void expect_check(BlockAllocator &a, const char *tag) {
  std::string msg = a.check();
  if (msg.rfind(tag, 0) != 0) {
    std::printf("FAIL: expected %s, got \"%s\"\n", tag, msg.c_str());
    ++failures;
  }
}

static void test_check_names_the_invariant_that_is_broken() {
  {
    BlockAllocator a = healthy();
    CHECK(a.check().empty());
  }
  {  // I2: a count that disagrees with the tables
    BlockAllocator a = healthy();
    Access::ref(a)[0] = 5;
    expect_check(a, "I2");
  }
  {  // I2: a table that lists a block that does not exist
    BlockAllocator a = healthy();
    Access::table(a, 3).push_back(99);
    expect_check(a, "I2");
  }
  {  // I1: a block that is referenced and also free
    BlockAllocator a = healthy();
    Access::free(a).push_back(0);
    expect_check(a, "I1");
  }
  {  // I1: a block that nothing references and is not free
    BlockAllocator a = healthy();
    Access::free(a).pop_back();
    expect_check(a, "I1");
  }
  {  // I1: the same block on the free stack twice
    BlockAllocator a = healthy();
    Access::free(a).push_back(Access::free(a).back());
    expect_check(a, "I1");
  }
  {  // I1: a referenced block on the free stack twice (the other I1 checks cannot see it)
    BlockAllocator a = healthy();
    Access::free(a).push_back(0);
    Access::free(a).push_back(0);
    expect_check(a, "I1: block 0 is on the free stack 2 times");
  }
  {  // I3: more tokens than the blocks hold
    BlockAllocator a = healthy();
    Access::tokens(a, 3) = 9;
    expect_check(a, "I3");
  }
  {  // I3 again, from the other side: fewer tokens than the blocks need (waste of a block or more)
    BlockAllocator a = healthy();
    Access::tokens(a, 1) = 1;
    expect_check(a, "I3");
  }
}

int main() {
  test_the_free_stack_hands_out_block_0_first_and_takes_blocks_back_in_order();
  test_a_block_is_taken_only_when_the_last_one_is_full();
  test_fork_shares_blocks_and_writing_to_a_shared_block_copies_it();
  test_a_fork_with_a_full_last_block_needs_a_new_block_not_a_copy();
  test_admission_asks_the_watermark_and_the_reserve();
  test_accounting();
  test_the_longest_admissible_sequence_is_the_pool_less_the_watermark();
  test_violating_a_precondition_aborts();
  test_random_operations_keep_the_invariants();
  test_check_names_the_invariant_that_is_broken();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("block_allocator_test: all passed\n");
  return 0;
}
