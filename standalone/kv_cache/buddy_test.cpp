#include <csignal>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "buddy_allocator.h"
#include "scheduler.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using namespace kvcache;
using Blocks = std::vector<std::pair<int64_t, int64_t>>;

namespace kvcache {
struct BuddyTestAccess {
  static std::vector<std::set<int64_t>> &free(BuddyAllocator &a) { return a.free_; }
  static int64_t &tokens(BuddyAllocator &a, SeqId s) { return a.held_.at(s).tokens; }
  static int64_t &start(BuddyAllocator &a, SeqId s) { return a.held_.at(s).start; }
};
}  // namespace kvcache
using Access = kvcache::BuddyTestAccess;

static bool aborts(const std::function<void()> &fn) {
  pid_t pid = fork();
  if (pid == 0) {
    std::freopen("/dev/null", "w", stderr);
    fn();
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

static void test_a_capacity_that_is_not_a_power_of_two_is_cut_into_aligned_chunks() {
  BuddyAllocator a(15728, Reservation::Oracle, 2048);  // 8192 + 4096 + 2048 + 1024 + 256 + 64 + 32 + 16
  CHECK(a.free_blocks() == Blocks({{0, 8192}, {8192, 4096}, {12288, 2048}, {14336, 1024},
                                   {15360, 256}, {15616, 64}, {15680, 32}, {15712, 16}}));
  CHECK(a.free_slots() == 15728 && a.largest_free() == 8192 && a.max_admissible() == 8192);
  CHECK(a.check().empty());
  BuddyAllocator p(64, Reservation::Oracle, 64);  // already a power of two: one chunk
  CHECK(p.free_blocks() == Blocks({{0, 64}}) && p.max_admissible() == 64);
}

static void test_reservations_are_rounded_up_to_a_power_of_two() {
  BuddyAllocator max(1000, Reservation::Max, 200), pow2(1000, Reservation::Pow2, 200),
      oracle(1000, Reservation::Oracle, 200);
  CHECK(max.reservation(10, 5) == 256);     // 200 -> 256
  CHECK(pow2.reservation(10, 5) == 32);     // 10 + 8 = 18 -> 32
  CHECK(pow2.reservation(150, 100) == 256); // min(200, 150 + 128) = 200 -> 256
  CHECK(oracle.reservation(10, 5) == 16);   // 15 -> 16
  CHECK(oracle.reservation(10, 6) == 16);   // 16 stays 16
  CHECK(oracle.reservation(10, 7) == 32);   // 17 -> 32
  BuddyAllocator small(100, Reservation::Oracle, 60);  // largest chunk 64: reservations are capped at it
  CHECK(small.reservation(40, 24) == 64 && small.reservation(60, 4) == 64);
}

static void test_a_block_is_split_to_make_room_and_the_lowest_start_is_used() {
  BuddyAllocator a(16, Reservation::Oracle, 16);
  a.admit(1, 1, 1, 2);  // 3 -> a block of 4: 16 splits into 8 + 8, 8 into 4 + 4
  CHECK(a.start_of(1) == 0 && a.allocated(1) == 4);
  CHECK(a.free_blocks() == Blocks({{4, 4}, {8, 8}}));
  a.admit(2, 1, 1, 2);  // the next block of 4 is the free one at 4
  CHECK(a.start_of(2) == 4 && a.free_blocks() == Blocks({{8, 8}}));
  a.admit(3, 1, 1, 6);  // 7 -> 8: the block at 8
  CHECK(a.start_of(3) == 8 && a.free_blocks().empty() && a.free_slots() == 0);
  CHECK(!a.can_admit(1, 0, 1, 1));  // nothing is free
  CHECK(a.check().empty());
}

static void test_freed_buddies_merge_and_other_neighbours_do_not() {
  BuddyAllocator a(16, Reservation::Oracle, 16);
  for (int i = 0; i < 4; ++i)
    a.admit(i, 1, 1, 2);  // four blocks of 4 at 0, 4, 8, 12
  CHECK(a.start_of(0) == 0 && a.start_of(1) == 4 && a.start_of(2) == 8 && a.start_of(3) == 12);
  a.release(1);  // 4..8 is free, its buddy (0) is held
  CHECK(a.free_blocks() == Blocks({{4, 4}}));
  a.release(2);  // 8..12 is free; it is adjacent to 4..8 but not its buddy (the buddy of 8 is 12)
  CHECK(a.free_blocks() == Blocks({{4, 4}, {8, 4}}));
  CHECK(a.free_slots() == 8 && a.largest_free() == 4);  // 8 free slots, but no block of 8: stranded
  a.release(0);  // 0..4 and 4..8 are buddies: they merge to 0..8
  CHECK(a.free_blocks() == Blocks({{0, 8}, {8, 4}}));
  a.release(3);  // 12..16 and 8..12 merge to 8..16, which merges with 0..8 to the whole
  CHECK(a.free_blocks() == Blocks({{0, 16}}));
  CHECK(a.check().empty());
}

static void test_everything_released_gives_back_the_original_chunks() {
  BuddyAllocator a(15728, Reservation::Oracle, 2048);
  const Blocks original = a.free_blocks();
  std::mt19937 rng(1);
  std::vector<SeqId> live;
  for (int i = 0; i < 400; ++i) {
    int64_t len = std::uniform_int_distribution<int>(2, 2000)(rng);
    if (a.can_admit(1, 0, len / 2, len - len / 2)) {
      a.admit(i, 1, len / 2, len - len / 2);
      live.push_back(i);
    } else if (!live.empty()) {
      size_t j = std::uniform_int_distribution<size_t>(0, live.size() - 1)(rng);
      a.release(live[j]);
      live.erase(live.begin() + j);
    }
    CHECK(a.check().empty());
  }
  for (SeqId s : live)
    a.release(s);
  CHECK(a.free_blocks() == original);
}

static void test_a_sequence_cannot_grow_past_its_block() {
  BuddyAllocator a(32, Reservation::Oracle, 32);
  a.admit(1, 3, 2, 3);  // 5 -> 8 slots, 3 stored
  for (int i = 0; i < 5; ++i)
    a.append(1);
  CHECK(a.filled(1) == 8 && a.allocated(1) == 8);
  CHECK(aborts([&] { BuddyAllocator b(32, Reservation::Oracle, 32); b.admit(1, 8, 2, 3); b.append(1); }));
  CHECK(aborts([&] { BuddyAllocator b(32, Reservation::Oracle, 32); b.admit(1, 9, 2, 3); }));  // 9 > 8
  CHECK(aborts([&] { BuddyAllocator b(32, Reservation::Oracle, 32); b.admit(1, 1, 2, 3); b.admit(1, 1, 2, 3); }));
  CHECK(aborts([&] { BuddyAllocator b(32, Reservation::Oracle, 32); b.release(9); }));
  CHECK(aborts([&] { BuddyAllocator b(100, Reservation::Max, 65); }));  // 65 -> 128 > the largest chunk 64
  CHECK(!aborts([&] { BuddyAllocator b(100, Reservation::Max, 64); }));
}

static void test_the_scheduler_rejects_what_the_largest_chunk_cannot_hold() {
  BuddyAllocator a(100, Reservation::Oracle, 64);  // chunks 64 + 32 + 4
  CHECK(a.max_admissible() == 64);
  SimResult r = simulate(a, {{0, 0, 40, 25}, {1, 0, 30, 30}}, 64, true);  // 65 and 60 slots
  CHECK(r.rejected == 1 && r.finished == 1 && r.error.empty());
}

static void test_the_buddy_strands_more_than_first_fit_does() {
  // the same random workloads: buddy rounding and splitting leave more memory in unusable pieces
  int64_t buddy = 0, first_fit = 0;
  for (int seed = 0; seed < 20; ++seed) {
    std::mt19937 rng(seed);
    std::vector<Request> reqs;
    for (int i = 0; i < 60; ++i)
      reqs.push_back({i, std::uniform_int_distribution<int>(0, 30)(rng),
                      std::uniform_int_distribution<int>(1, 50)(rng),
                      std::uniform_int_distribution<int>(1, 50)(rng)});
    BuddyAllocator b(300, Reservation::Oracle, 128);
    ContiguousAllocator f(300, Reservation::Oracle, 128);
    for (const StepRecord &s : simulate(b, reqs, 128, true).records)
      buddy += s.external + s.internal;
    for (const StepRecord &s : simulate(f, reqs, 128, true).records)
      first_fit += s.external + s.internal;
  }
  CHECK(buddy > first_fit);
}

static void test_check_names_what_is_broken() {
  auto expect = [](BuddyAllocator &a, const char *tag) {
    std::string msg = a.check();
    if (msg.rfind(tag, 0) != 0) {
      std::printf("FAIL: expected %s, got \"%s\"\n", tag, msg.c_str());
      ++failures;
    }
  };
  auto healthy = [] {
    BuddyAllocator a(16, Reservation::Oracle, 16);
    a.admit(1, 1, 1, 2);  // [0,4)
    a.admit(2, 1, 1, 6);  // [8,16)... the 8 at 8
    return a;             // free: [4,8)
  };
  {
    BuddyAllocator a = healthy();
    CHECK(a.check().empty());
  }
  {
    BuddyAllocator a = healthy();
    Access::free(a)[2].clear();  // the free block [4,8) disappears: a gap
    expect(a, "I5: gap");
  }
  {
    BuddyAllocator a = healthy();
    Access::free(a)[2].insert(0);  // a free block over a held one: overlap
    expect(a, "I5: overlap");
  }
  {
    BuddyAllocator a = healthy();
    Access::free(a)[2].clear();
    Access::free(a)[2].insert(2);  // misaligned
    expect(a, "I5: the free block at 2 is not aligned");
  }
  {
    BuddyAllocator a = healthy();
    Access::start(a, 2) = 4;  // a held block of 8 that is not aligned to 8
    expect(a, "I5: sequence 2 holds a block that is not an aligned power of two");
  }
  {
    BuddyAllocator a = healthy();
    Access::tokens(a, 1) = 99;
    expect(a, "I5: sequence 1 holds 99 tokens");
  }
  {  // two free buddies that were not merged: split [4,8) into [4,6) and [6,8)
    BuddyAllocator a = healthy();
    Access::free(a)[2].clear();
    Access::free(a)[1].insert(4);
    Access::free(a)[1].insert(6);
    expect(a, "I5: the free blocks at 4 and 6 are buddies and not merged");
  }
  {  // the blocks end before the capacity
    BuddyAllocator a = healthy();
    Access::free(a)[2].clear();
    Access::free(a)[1].insert(4);  // [4,6) only: ends at 6 but the held block starts at 8: a gap
    expect(a, "I5: gap");
  }
}

int main() {
  test_a_capacity_that_is_not_a_power_of_two_is_cut_into_aligned_chunks();
  test_reservations_are_rounded_up_to_a_power_of_two();
  test_a_block_is_split_to_make_room_and_the_lowest_start_is_used();
  test_freed_buddies_merge_and_other_neighbours_do_not();
  test_everything_released_gives_back_the_original_chunks();
  test_a_sequence_cannot_grow_past_its_block();
  test_the_scheduler_rejects_what_the_largest_chunk_cannot_hold();
  test_the_buddy_strands_more_than_first_fit_does();
  test_check_names_what_is_broken();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("buddy_test: all passed\n");
  return 0;
}
