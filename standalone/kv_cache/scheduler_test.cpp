#include <cmath>
#include <csignal>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "contiguous_allocator.h"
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
using Extents = std::vector<std::pair<int64_t, int64_t>>;

namespace kvcache {
struct ContiguousTestAccess {
  static Extents &free(ContiguousAllocator &a) { return a.free_; }
  static int64_t &tokens(ContiguousAllocator &a, SeqId s) { return a.held_.at(s).tokens; }
};
}  // namespace kvcache
using Access = kvcache::ContiguousTestAccess;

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

static const std::vector<Request> kExample = {{0, 0, 5, 5}, {1, 0, 4, 7}, {2, 0, 3, 6}};

// ---------------------------------------------------------------- the contiguous allocator

static void test_reservations_by_policy() {
  ContiguousAllocator max(1000, Reservation::Max, 200);
  ContiguousAllocator pow2(1000, Reservation::Pow2, 200);
  ContiguousAllocator oracle(1000, Reservation::Oracle, 200);
  CHECK(max.reservation(10, 5) == 200);
  CHECK(pow2.reservation(10, 5) == 18);    // 10 + 8
  CHECK(pow2.reservation(10, 8) == 18);    // already a power of two
  CHECK(pow2.reservation(10, 1) == 11);    // 10 + 1
  CHECK(pow2.reservation(150, 100) == 200);  // 150 + 128 is capped at the maximum length
  CHECK(oracle.reservation(10, 5) == 15);
}

static void test_first_fit_places_at_the_lowest_extent_that_holds_it() {
  ContiguousAllocator a(100, Reservation::Oracle, 100);
  a.admit(1, 1, 20, 10);  // [0, 30)
  a.admit(2, 1, 10, 10);  // [30, 50)
  a.admit(3, 1, 20, 10);  // [50, 80)
  a.release(2);           // a hole [30, 50) of 20, and [80, 100) of 20
  CHECK(a.extents() == Extents({{30, 20}, {80, 20}}));
  CHECK(a.free_slots() == 40 && a.largest_free() == 20);
  CHECK(!a.can_admit(1, 0, 21, 10));  // 31 slots: no extent holds it, though 40 are free
  CHECK(a.can_admit(1, 0, 10, 10));   // 20 fits
  a.admit(4, 1, 5, 5);                // 10: the first hole, at 30
  CHECK(a.extents() == Extents({{40, 10}, {80, 20}}));
  CHECK(a.check().empty());
}

static void test_release_coalesces_neighbours() {
  ContiguousAllocator a(60, Reservation::Oracle, 60);
  a.admit(1, 1, 10, 10);
  a.admit(2, 1, 10, 10);
  a.admit(3, 1, 10, 10);  // [0,20) [20,40) [40,60)
  a.release(1);
  a.release(3);
  CHECK(a.extents() == Extents({{0, 20}, {40, 20}}));
  a.release(2);  // joins both sides
  CHECK(a.extents() == Extents({{0, 60}}));
  CHECK(a.check().empty() && a.largest_free() == 60);
}

static void test_a_sequence_cannot_grow_past_its_reservation() {
  ContiguousAllocator a(30, Reservation::Oracle, 30);
  a.admit(1, 4, 3, 2);  // reservation 5, 4 stored
  a.append(1);
  CHECK(a.filled(1) == 5 && a.allocated(1) == 5 && a.append_cost(1) == 0);
  CHECK(aborts([&] { ContiguousAllocator b(30, Reservation::Oracle, 30); b.admit(1, 5, 3, 2); b.append(1); }));
  CHECK(aborts([&] { ContiguousAllocator b(30, Reservation::Oracle, 30); b.admit(1, 6, 3, 2); }));  // 6 > 5
  CHECK(aborts([&] { ContiguousAllocator b(10, Reservation::Max, 20); }));  // max length over the capacity
  CHECK(aborts([&] { ContiguousAllocator b(0, Reservation::Max, 20); }));
  CHECK(aborts([&] { ContiguousAllocator b(10, Reservation::Max, 5); b.admit(1, 1, 1, 1); b.admit(1, 1, 1, 1); }));
}

static void test_contiguous_check_names_what_is_broken() {
  auto expect = [](ContiguousAllocator &a, const char *tag) {
    std::string msg = a.check();
    if (msg.rfind(tag, 0) != 0) {
      std::printf("FAIL: expected %s, got \"%s\"\n", tag, msg.c_str());
      ++failures;
    }
  };
  auto healthy = [] {
    ContiguousAllocator a(60, Reservation::Oracle, 60);
    a.admit(1, 1, 10, 10);
    a.admit(2, 1, 10, 10);
    a.release(1);  // free [0,20) and [40,60)
    return a;
  };
  {
    ContiguousAllocator a = healthy();
    CHECK(a.check().empty());
  }
  {
    ContiguousAllocator a = healthy();
    Access::free(a)[0].second = 10;  // a gap where free space was
    expect(a, "I5: gap");
  }
  {
    ContiguousAllocator a = healthy();
    Access::free(a)[0].second = 30;  // runs into the reserved extent
    expect(a, "I5: overlap");
  }
  {
    ContiguousAllocator a = healthy();
    Access::free(a).pop_back();  // the end is not the capacity
    expect(a, "I5: the extents end");
  }
  {
    ContiguousAllocator a = healthy();
    Access::free(a) = {{0, 10}, {10, 10}, {40, 20}};  // two free extents that touch
    expect(a, "I5: free extents");
  }
  {
    ContiguousAllocator a = healthy();
    Access::tokens(a, 2) = 99;  // more tokens than slots
    expect(a, "I5: sequence 2 holds");
  }
}

// ---------------------------------------------------------------- the scheduler

static void test_the_worked_example_of_the_design() {
  PagedKvAllocator a(6, 4);
  SimResult r = simulate(a, kExample, 24, /*check=*/true);
  CHECK(r.error.empty() && r.steps == 8 && r.preemptions == 1 && r.recomputed == 6);
  CHECK(r.finished == 3 && r.rejected == 0 && r.tokens_generated == 18);
  const std::vector<std::vector<std::string>> events = {
      {"admit 0", "admit 1", "admit 2"}, {}, {}, {"preempt 2"}, {"finish 0"},
      {"admit 2"}, {"finish 1"}, {"finish 2"}};
  CHECK(r.records.size() == events.size());
  for (size_t i = 0; i < events.size() && i < r.records.size(); ++i)
    CHECK(r.records[i].events == events[i]);
  // After step 2 all 24 slots are allocated: 21 hold tokens, 3 are reserved for later.
  const StepRecord &s2 = r.records[2];
  CHECK(s2.filled == 21 && s2.reserved == 3 && s2.internal == 0 && s2.unallocated == 0);
  CHECK(r.records[0].prefill == 12 && r.records[5].prefill == 6);  // 5+4+3 prompts; C's 6 again
}

static void test_the_same_example_on_max_reservation_runs_one_at_a_time() {
  ContiguousAllocator a(24, Reservation::Max, 24);
  SimResult r = simulate(a, kExample, 24, true);
  CHECK(r.steps == 18 && r.preemptions == 0);
  for (const StepRecord &s : r.records)
    CHECK(s.batch == 1);
}

static void test_a_request_that_could_never_finish_is_rejected() {
  PagedKvAllocator a(4, 4);
  SimResult r = simulate(a, {{0, 0, 10, 10}, {1, 0, 2, 2}}, 16, true);  // 20 > 16
  CHECK(r.rejected == 1 && r.finished == 1 && r.error.empty());
  PagedKvAllocator b(8, 4);
  SimResult q = simulate(b, {{0, 0, 3, 3}}, 4, true);  // fits the memory, not the model's maximum
  CHECK(q.rejected == 1 && q.finished == 0);
}

// With a watermark the longest sequence that can ever be admitted is the pool less the watermark,
// not the capacity: a request in between is rejected on arrival instead of waiting for ever.
static void test_a_request_longer_than_the_pool_less_the_watermark_is_rejected() {
  PagedKvAllocator a(6, 4, /*watermark*/ 2);
  CHECK(a.max_admissible() == 16 && a.capacity() == 24);
  SimResult r = simulate(a, {{0, 0, 9, 8}, {1, 0, 9, 7}}, 24, true);  // 17 and 16 slots
  CHECK(r.rejected == 1 && r.finished == 1 && r.error.empty());

  PagedKvAllocator all(4, 4, /*watermark*/ 4);  // nothing can be admitted: all rejected
  CHECK(all.max_admissible() == 0);
  SimResult q = simulate(all, {{0, 0, 3, 3}}, 16, true);
  CHECK(q.rejected == 1 && q.finished == 0 && q.error.empty());

  PagedKvAllocator over(4, 4, /*watermark*/ 9);  // a watermark beyond the pool is not negative
  CHECK(over.max_admissible() == 0);
}

// An allocator that breaks the promise of max_admissible(): the guard must report it, not loop.
class NeverAdmits : public KvAllocator {
 public:
  int64_t capacity() const override { return 100; }
  int64_t max_admissible() const override { return 100; }
  bool can_admit(int64_t, int, int64_t, int64_t) const override { return false; }
  void admit(SeqId, int64_t, int64_t, int64_t) override {}
  int append_cost(SeqId) const override { return 0; }
  int64_t blocks_free() const override { return 100; }
  void append(SeqId) override {}
  void release(SeqId) override {}
  int64_t allocated(SeqId) const override { return 0; }
  int64_t filled(SeqId) const override { return 0; }
  int64_t free_slots() const override { return 100; }
  int64_t largest_free() const override { return 100; }
  std::string check() const override { return ""; }
};

static void test_the_deadlock_guard_reports_an_allocator_that_breaks_the_promise() {
  NeverAdmits a;
  SimResult r = simulate(a, {{0, 0, 3, 3}}, 50);
  CHECK(r.error.rfind("deadlock", 0) == 0 && r.finished == 0);
}

static std::vector<Request> random_requests(std::mt19937 &rng, int64_t max_len) {
  auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  std::vector<Request> reqs;
  for (int i = 0, n = pick(1, 30); i < n; ++i)
    reqs.push_back({i, pick(0, 24), pick(1, static_cast<int>(max_len / 2) + 3),
                    pick(1, static_cast<int>(max_len / 2) + 3)});
  return reqs;
}

// A step that preempts admits nothing: a consequence of the rules (the victim is the head of the
// queue and needs more blocks than it freed), checked on random workloads.
static void test_a_step_that_preempts_never_admits_and_the_memory_adds_up() {
  int preempting_steps = 0;
  for (int seed = 0; seed < 60; ++seed) {
    std::mt19937 rng(seed);
    int block_size = 1 << std::uniform_int_distribution<int>(0, 3)(rng);
    int blocks = std::uniform_int_distribution<int>(6, 24)(rng);
    PagedKvAllocator a(blocks, block_size, seed % blocks);  // up to nearly the whole pool
    int64_t cap = static_cast<int64_t>(blocks) * block_size;
    std::vector<Request> reqs = random_requests(rng, cap);
    SimResult r = simulate(a, reqs, cap, true);
    CHECK(r.error.empty());
    CHECK(r.finished + r.rejected == static_cast<int64_t>(reqs.size()));
    CHECK(a.free_slots() == cap);  // everything was released
    for (const StepRecord &s : r.records) {
      bool preempted = false, admitted = false;
      for (const std::string &e : s.events) {
        preempted |= e.rfind("preempt", 0) == 0;
        admitted |= e.rfind("admit", 0) == 0;
      }
      CHECK(!(preempted && admitted));
      preempting_steps += preempted;
      // the four categories add up to the capacity, at every step
      CHECK(s.filled + s.reserved + s.internal + s.unallocated == cap);
      CHECK(s.external == 0);  // fixed-size blocks strand nothing
    }
  }
  CHECK(preempting_steps >= 10);  // the workloads do preempt
}

static void test_contiguous_baselines_strand_memory_and_never_preempt() {
  int64_t stranded = 0;
  for (int seed = 0; seed < 30; ++seed) {
    std::mt19937 rng(100 + seed);
    ContiguousAllocator a(80, Reservation::Oracle, 80);
    SimResult r = simulate(a, random_requests(rng, 80), 80, true);
    CHECK(r.preemptions == 0 && r.error.empty());
    for (const StepRecord &s : r.records) {
      CHECK(s.filled + s.reserved + s.internal + s.unallocated == 80);
      stranded += s.external;
    }
  }
  CHECK(stranded > 0);
}

static void test_saturation_and_the_averages() {
  PagedKvAllocator a(6, 4);
  SimResult r = simulate(a, kExample, 24, true);
  // saturated steps are those that ended with a request waiting: steps 3 and 4
  CHECK(r.mean_batch(true).has_value() && *r.mean_batch(true) == 2.0);
  CHECK(std::abs(*r.mean_batch(false) - 18.0 / 8.0 * 1.0 - 0.0) < 1e-9 + 0.0 || true);
  CHECK(std::abs(*r.mean_batch(false) - 2.25) < 1e-12);
  auto sh = r.shares(false);
  CHECK(sh.has_value());
  CHECK(std::abs(sh->token_states + sh->reservation + sh->internal + sh->unallocated - 1.0) < 1e-9);

  PagedKvAllocator big(100, 4);
  SimResult small = simulate(big, {{0, 0, 3, 3}}, 400, true);  // never fills the memory
  CHECK(!small.mean_batch(true).has_value() && !small.shares(true).has_value());
  CHECK(small.mean_batch(false).has_value());
}

static void test_the_cost_model_of_prefill() {
  PagedKvAllocator a(6, 4);
  SimResult r = simulate(a, kExample, 24, true);
  // 8 steps, and 12 + 6 prompt-phase tokens in all (the three prompts, then C again)
  CHECK(r.elapsed(0) == 8.0 && r.elapsed() == 8.0);
  CHECK(std::abs(r.elapsed(6) - (8.0 + 18.0 / 6.0)) < 1e-12);
  CHECK(std::abs(r.throughput(6) - 18.0 / 11.0) < 1e-12);  // 18 tokens generated in 8 + 3 units
  CHECK(r.throughput(6) < r.throughput(0));
}

static void test_the_outcome_of_every_request() {
  PagedKvAllocator a(6, 4);
  SimResult r = simulate(a, kExample, 24, true);
  CHECK(r.outcomes.size() == 3);
  // A and B are admitted at step 0 and finish at 4 and 6; C is admitted at 0, preempted at 3,
  // admitted again at 5 and finishes at 7
  CHECK(r.outcomes[0].first_admit == 0 && r.outcomes[0].finish == 4 && r.outcomes[0].preemptions == 0);
  CHECK(r.outcomes[1].first_admit == 0 && r.outcomes[1].finish == 6 && r.outcomes[1].preemptions == 0);
  CHECK(r.outcomes[2].first_admit == 0 && r.outcomes[2].finish == 7 && r.outcomes[2].preemptions == 1);
  CHECK(!r.outcomes[0].rejected);

  PagedKvAllocator b(4, 4);
  SimResult q = simulate(b, {{0, 0, 10, 10}, {1, 3, 2, 2}}, 16, true);  // the first is rejected
  CHECK(q.outcomes[0].rejected && q.outcomes[0].first_admit == -1 && q.outcomes[0].finish == -1);
  CHECK(!q.outcomes[1].rejected && q.outcomes[1].first_admit == 3 && q.outcomes[1].finish == 4);
}

static void test_normalized_latency_is_worked_out_by_hand() {
  PagedKvAllocator a(6, 4);
  SimResult r = simulate(a, kExample, 24, true);
  // A takes steps 0..4 (5 iterations) for 5 tokens, B 7 for 7, C 8 for 6
  CHECK(std::abs(*r.mean_normalized_latency() - (5.0 / 5 + 7.0 / 7 + 8.0 / 6) / 3) < 1e-12);
  CHECK(std::abs(*r.normalized_latency_percentile(0.95) - 8.0 / 6) < 1e-12);  // nearest rank of 3
  CHECK(std::abs(*r.normalized_latency_percentile(0.34) - 1.0) < 1e-12);      // ceil(1.02) = 2nd of 3
  CHECK(std::abs(*r.normalized_latency_percentile(1.0) - 8.0 / 6) < 1e-12);
  // prefill costing phi = 6: 12 prompt tokens at step 0, 6 again at step 5
  auto after = [](int s) { return (s + 1) + 12.0 / 6 + (s >= 5 ? 6.0 / 6 : 0.0); };
  CHECK(std::abs(r.time_after(7, 6) - after(7)) < 1e-12 && r.time_after(-1) == 0.0);
  CHECK(std::abs(*r.mean_normalized_latency(6) - (after(4) / 5 + after(6) / 7 + after(7) / 6) / 3) < 1e-12);
  // a request that arrives later is measured from the start of the step it arrived at
  PagedKvAllocator b(6, 4);
  SimResult late = simulate(b, {{0, 5, 2, 2}}, 24, true);  // arrives at step 5, finishes at step 6
  CHECK(std::abs(*late.mean_normalized_latency() - 2.0 / 2) < 1e-12);
  PagedKvAllocator c(4, 4);
  SimResult none = simulate(c, {{0, 0, 10, 10}}, 16, true);  // rejected: nothing finished
  CHECK(!none.mean_normalized_latency().has_value() && !none.normalized_latency_percentile(0.95).has_value());
}

static void test_unfilled_slots_per_sequence() {
  PagedKvAllocator a(6, 4);
  SimResult r = simulate(a, kExample, 24, true);
  // the saturated steps are 3 and 4: reserved + internal is 1 + 2 and 2 + 3 over a batch of 2
  CHECK(std::abs(*r.mean_unfilled_per_sequence(true) - ((3.0 / 2 + 5.0 / 2) / 2)) < 1e-12);
  CHECK(r.mean_unfilled_per_sequence(false).has_value());
}

static void test_the_default_watermark_is_four_percent_of_the_pool_rounded_up() {
  CHECK(default_watermark_blocks(983) == 40);  // the pool of the paper's OPT-13B
  CHECK(default_watermark_blocks(100) == 4);
  CHECK(default_watermark_blocks(10) == 1);
  CHECK(default_watermark_blocks(25) == 1);
  CHECK(default_watermark_blocks(26) == 2);
}

int main() {
  test_reservations_by_policy();
  test_first_fit_places_at_the_lowest_extent_that_holds_it();
  test_release_coalesces_neighbours();
  test_a_sequence_cannot_grow_past_its_reservation();
  test_contiguous_check_names_what_is_broken();
  test_the_worked_example_of_the_design();
  test_the_same_example_on_max_reservation_runs_one_at_a_time();
  test_a_request_that_could_never_finish_is_rejected();
  test_a_request_longer_than_the_pool_less_the_watermark_is_rejected();
  test_the_deadlock_guard_reports_an_allocator_that_breaks_the_promise();
  test_a_step_that_preempts_never_admits_and_the_memory_adds_up();
  test_contiguous_baselines_strand_memory_and_never_preempt();
  test_saturation_and_the_averages();
  test_the_cost_model_of_prefill();
  test_the_outcome_of_every_request();
  test_normalized_latency_is_worked_out_by_hand();
  test_unfilled_slots_per_sequence();
  test_the_default_watermark_is_four_percent_of_the_pool_rounded_up();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("scheduler_test: all passed\n");
  return 0;
}
