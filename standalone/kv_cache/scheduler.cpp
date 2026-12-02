#include "scheduler.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <unordered_map>
#include "log/forge_log.h"

namespace kvcache {

double SimResult::elapsed(int64_t phi) const {
  int64_t prefill = 0;
  for (const auto &r : records)
    prefill += r.prefill;
  return static_cast<double>(steps) + (phi > 0 ? static_cast<double>(prefill) / phi : 0.0);
}

double SimResult::throughput(int64_t phi) const {
  return static_cast<double>(tokens_generated) / elapsed(phi);
}

double SimResult::time_after(int64_t step, int64_t phi) const {
  double total = 0;
  for (int64_t i = 0; i <= step && i < static_cast<int64_t>(records.size()); ++i)
    total += 1.0 + (phi > 0 ? static_cast<double>(records[i].prefill) / phi : 0.0);
  return total;
}

static std::vector<double> normalized_latencies(const SimResult &r, int64_t phi) {
  // the time at the end of every step, once, so that the cost is linear
  std::vector<double> after(r.records.size() + 1, 0.0);  // after[s + 1] = time after step s
  for (size_t i = 0; i < r.records.size(); ++i)
    after[i + 1] = after[i] + 1.0 + (phi > 0 ? static_cast<double>(r.records[i].prefill) / phi : 0.0);
  std::vector<double> out;
  for (const RequestOutcome &o : r.outcomes)
    if (o.finish >= 0)
      out.push_back((after[o.finish + 1] - after[o.arrival]) / static_cast<double>(o.output));
  return out;
}

std::optional<double> SimResult::mean_normalized_latency(int64_t phi) const {
  std::vector<double> v = normalized_latencies(*this, phi);
  if (v.empty())
    return std::nullopt;
  double total = 0;
  for (double x : v)
    total += x;
  return total / static_cast<double>(v.size());
}

std::optional<double> SimResult::normalized_latency_percentile(double p, int64_t phi) const {
  std::vector<double> v = normalized_latencies(*this, phi);
  if (v.empty())
    return std::nullopt;
  std::sort(v.begin(), v.end());
  size_t rank = static_cast<size_t>(std::ceil(p * static_cast<double>(v.size())));  // nearest rank
  return v[std::min(std::max<size_t>(rank, 1), v.size()) - 1];
}

std::optional<double> SimResult::mean_unfilled_per_sequence(bool saturated_only) const {
  int64_t n = 0;
  double total = 0;
  for (const auto &r : records)
    if ((r.saturated || !saturated_only) && r.batch > 0) {
      ++n;
      total += static_cast<double>(r.reserved + r.internal) / static_cast<double>(r.batch);
    }
  if (n == 0)
    return std::nullopt;
  return total / static_cast<double>(n);
}

std::optional<double> SimResult::mean_batch(bool saturated_only) const {
  int64_t n = 0, total = 0;
  for (const auto &r : records)
    if (r.saturated || !saturated_only) {
      ++n;
      total += r.batch;
    }
  if (n == 0)
    return std::nullopt;
  return static_cast<double>(total) / n;
}

std::optional<SimResult::Shares> SimResult::shares(bool saturated_only) const {
  int64_t n = 0, filled = 0, reserved = 0, internal = 0, unallocated = 0;
  for (const auto &r : records)
    if (r.saturated || !saturated_only) {
      ++n;
      filled += r.filled;
      reserved += r.reserved;
      internal += r.internal;
      unallocated += r.unallocated;
    }
  if (n == 0)
    return std::nullopt;
  double whole = static_cast<double>(filled + reserved + internal + unallocated);
  return Shares{filled / whole, reserved / whole, internal / whole, unallocated / whole};
}

int default_watermark_blocks(int num_blocks) {
  return static_cast<int>(std::ceil(0.04 * num_blocks));
}

static bool arrives_before(const Request &a, const Request &b) {
  return a.arrival != b.arrival ? a.arrival < b.arrival : a.id < b.id;
}

SimResult simulate(KvAllocator &allocator, std::vector<Request> requests, int64_t max_len,
                   bool check) {
  SimResult res;
  std::sort(requests.begin(), requests.end(), arrives_before);
  std::deque<Request> pending(requests.begin(), requests.end());
  std::deque<Request> waiting;  // in arrival order; erasing the front is cheap
  std::vector<Request> running;  // in arrival order
  std::unordered_map<int64_t, int64_t> generated;
  std::unordered_map<int64_t, size_t> outcome_of;  // request id -> index in res.outcomes
  const int64_t limit = std::min(allocator.max_admissible(), max_len);
  int64_t t = 0;

  while (!pending.empty() || !waiting.empty() || !running.empty()) {
    while (!pending.empty() && pending.front().arrival <= t) {
      Request r = pending.front();
      pending.pop_front();
      outcome_of[r.id] = res.outcomes.size();
      res.outcomes.push_back({r.id, r.arrival, r.prompt, r.output});
      if (r.prompt + r.output > limit) {
        ++res.rejected;
        res.outcomes.back().rejected = true;
        FORGE_LOG(Info, "kv-scheduler") << "step=" << t << " request " << r.id << " rejected: prompt+output="
                                        << r.prompt + r.output << " is over the limit " << limit;
      } else {
        waiting.push_back(r);
      }
    }

    StepRecord rec;
    rec.step = t;

    auto demand = [&] {
      int64_t d = 0;
      for (const Request &r : running)
        d += allocator.append_cost(r.id);
      return d;
    };

    bool preempted = false;
    while (demand() > allocator.blocks_free()) {
      Request victim = running.back();  // the latest arrival
      running.pop_back();
      rec.events.push_back("preempt " + std::to_string(victim.id));
      FORGE_LOG(Info, "kv-scheduler") << "step=" << t << " preempt request " << victim.id << ": the running ones need more blocks than the "
                                      << allocator.blocks_free() << " free";
      allocator.release(victim.id);
      // the queue is in arrival order already: the victim goes where its arrival says
      waiting.insert(std::upper_bound(waiting.begin(), waiting.end(), victim, arrives_before), victim);
      ++res.preemptions;
      ++res.outcomes[outcome_of[victim.id]].preemptions;
      preempted = true;
    }

    const int reserve = static_cast<int>(demand());  // the running ones are served first
    std::vector<int64_t> admitted;
    while (!waiting.empty() && !preempted) {
      const Request head = waiting.front();
      auto it = generated.find(head.id);
      const int64_t length = head.prompt + (it == generated.end() ? 0 : it->second);
      if (!allocator.can_admit(length + 1, reserve, head.prompt, head.output))
        break;
      allocator.admit(head.id, length + 1, head.prompt, head.output);
      if (it != generated.end())  // it was preempted: its tokens go through the prompt phase again
        res.recomputed += length;
      rec.prefill += length;
      ++generated[head.id];
      ++res.tokens_generated;
      admitted.push_back(head.id);
      if (res.outcomes[outcome_of[head.id]].first_admit < 0)
        res.outcomes[outcome_of[head.id]].first_admit = t;
      rec.events.push_back("admit " + std::to_string(head.id));
      FORGE_LOG(Debug, "kv-scheduler") << "step=" << t << " admit request " << head.id << " tokens=" << length + 1;
      running.push_back(head);
      waiting.pop_front();
    }

    if (running.empty() && !waiting.empty()) {
      res.error = "deadlock: nothing is running and request " + std::to_string(waiting.front().id) +
                  " cannot be admitted";
      FORGE_LOG(Error, "kv-scheduler") << "step=" << t << " " << res.error;
      return res;
    }
    for (const Request &r : running)
      if (std::find(admitted.begin(), admitted.end(), r.id) == admitted.end()) {
        allocator.append(r.id);
        ++generated[r.id];
        ++res.tokens_generated;
      }
    if (check) {
      std::string bad = allocator.check();
      if (!bad.empty()) {
        std::fprintf(stderr, "kvcache: invariant violated at step %lld: %s\n",
                     static_cast<long long>(t), bad.c_str());
        std::abort();
      }
    }

    // Measure, before the finished sequences leave.
    for (const Request &r : running) {
      const int64_t alloc = allocator.allocated(r.id), stored = allocator.filled(r.id);
      const int64_t final_len = r.prompt + r.output;
      rec.filled += stored;
      rec.reserved += std::max<int64_t>(0, std::min(alloc, final_len) - stored);
      rec.internal += std::max<int64_t>(0, alloc - final_len);
    }
    rec.unallocated = allocator.free_slots();
    rec.external = allocator.free_slots() - allocator.largest_free();
    rec.batch = static_cast<int64_t>(running.size());
    rec.saturated = !waiting.empty();

    for (auto it = running.begin(); it != running.end();) {
      if (generated[it->id] == it->output) {
        rec.events.push_back("finish " + std::to_string(it->id));
        res.outcomes[outcome_of[it->id]].finish = t;
        allocator.release(it->id);
        it = running.erase(it);
        ++res.finished;
      } else {
        ++it;
      }
    }
    res.records.push_back(std::move(rec));
    ++t;
    res.steps = t;
  }
  FORGE_LOG(Info, "kv-scheduler") << "done steps=" << res.steps << " finished=" << res.finished << " rejected=" << res.rejected
                                  << " preemptions=" << res.preemptions << " recomputed_tokens=" << res.recomputed;
  return res;
}

}  // namespace kvcache
