#include <chrono>
#include <cstdio>
#include <random>

#include "check.h"

using namespace planner;
using namespace std;

// Builds a graph op by op. Sizes are in bytes (f32 tensors: elements * 4).
struct Builder {
  Graph g;
  int input(const string &name) {
    g.values.push_back({name, 0, true, false});
    return static_cast<int>(g.values.size()) - 1;
  }
  int op(const string &name, vector<int> reads, int64_t size) {
    int v = static_cast<int>(g.values.size());
    g.values.push_back({name, size, false, false});
    g.ops.push_back({v, std::move(reads)});
    return v;
  }
};

// 4-layer MLP, batch 32. Each linear is transpose(W), matmul, add, relu, as the importer emits.
static Graph mlp() {
  Builder b;
  int x = b.input("x");
  const int64_t widths[] = {784, 512, 256, 128, 10};
  const int64_t batch = 32;
  for (int i = 0; i < 4; ++i) {
    string n = to_string(i);
    int64_t in = widths[i], out = widths[i + 1];
    int wt = b.op("wT" + n, {}, in * out * 4);  // transposed weight: a fresh buffer
    int mm = b.op("mm" + n, {x, wt}, batch * out * 4);
    int ad = b.op("add" + n, {mm}, batch * out * 4);
    x = i < 3 ? b.op("relu" + n, {ad}, batch * out * 4) : ad;
  }
  b.g.values[x].output = true;
  return b.g;
}

// 4 transformer layers: seq 128, d 512, 8 heads, ffn 2048. The residual adds
// keep each layer's input alive across the whole layer.
static Graph transformer() {
  Builder b;
  const int64_t seq = 128, d = 512, heads = 8, ffn = 2048;
  const int64_t act = seq * d * 4, scores = heads * seq * seq * 4, wide = seq * ffn * 4;
  int x = b.input("x");
  for (int i = 0; i < 4; ++i) {
    string n = to_string(i);
    int ln1 = b.op("ln1_" + n, {x}, act);
    int q = b.op("q" + n, {ln1}, act);
    int k = b.op("k" + n, {ln1}, act);
    int v = b.op("v" + n, {ln1}, act);
    int sc = b.op("scores" + n, {q, k}, scores);
    int pr = b.op("probs" + n, {sc}, scores);
    int cx = b.op("ctx" + n, {pr, v}, act);
    int pj = b.op("proj" + n, {cx}, act);
    int r1 = b.op("res1_" + n, {x, pj}, act);
    int ln2 = b.op("ln2_" + n, {r1}, act);
    int up = b.op("up" + n, {ln2}, wide);
    int gl = b.op("gelu" + n, {up}, wide);
    int dn = b.op("down" + n, {gl}, act);
    x = b.op("res2_" + n, {r1, dn}, act);
  }
  b.g.values[x].output = true;
  return b.g;
}

// 2000 random ops: mostly short-lived values, some read much later.
static Graph stress() {
  Builder b;
  mt19937 rng(2024);  // fixed seed: the numbers are reproducible
  auto pick = [&](int lo, int hi) { return uniform_int_distribution<int>(lo, hi)(rng); };
  const int64_t sizes[] = {4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20};
  b.input("x");
  for (int i = 0; i < 2000; ++i) {
    vector<int> reads;
    int made = static_cast<int>(b.g.values.size());
    for (int r = pick(1, 3); r > 0; --r) {
      bool recent = pick(0, 9) != 0;  // 90% read one of the last 16 values
      reads.push_back(recent ? pick(max(0, made - 16), made - 1) : pick(0, made - 1));
    }
    b.op("v" + to_string(i), reads, sizes[pick(0, 4)]);
  }
  b.g.values.back().output = true;
  return b.g;
}

struct Run {
  int64_t peak;
  double ms;
  bool ok;
};

template <typename F>
static Run run(const Graph &g, F planner_fn, int64_t alignment) {
  auto t0 = chrono::steady_clock::now();
  Plan p = planner_fn(g, alignment);
  double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
  return {p.peak, ms, check_plan(g, p, alignment).empty()};
}

int main() {
  const int64_t alignment = 64;
  struct Case {
    const char *name;
    Graph g;
  } cases[] = {{"mlp", mlp()}, {"transformer", transformer()}, {"stress", stress()}};

  printf("alignment %lld bytes; sizes in KiB\n", (long long)alignment);
  printf("%-12s %5s %10s %10s %10s %10s %7s %9s\n", "graph", "ops", "no-reuse", "lower", "greedy",
              "linscan", "saved", "gap");
  bool all_ok = true;
  for (const Case &c : cases) {
    int64_t none = total_size(c.g, alignment), lb = lower_bound(c.g, alignment);
    Run gr = run(c.g, plan_greedy, alignment), ls = run(c.g, plan_linear_scan, alignment);
    all_ok = all_ok && gr.ok && ls.ok;
    printf("%-12s %5zu %10.0f %10.0f %10.0f %10.0f %6.1f%% %8.1f%%%s\n", c.name, c.g.ops.size(),
                none / 1024.0, lb / 1024.0, gr.peak / 1024.0, ls.peak / 1024.0,
                100.0 * (none - gr.peak) / none, 100.0 * (gr.peak - lb) / lb,
                gr.ok && ls.ok ? "" : "  INVALID PLAN");
    printf("%-12s plan time: greedy %.2f ms, linear scan %.2f ms; linear scan is %.1f%% above greedy\n", "",
                gr.ms, ls.ms, 100.0 * (ls.peak - gr.peak) / gr.peak);
  }
  printf("saved = memory saved vs no reuse (greedy); gap = greedy peak above the lower bound\n");
  return all_ok ? 0 : 1;
}
