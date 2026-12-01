#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <utility>

#include "tile.h"

static int failures = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                           \
    }                                                                       \
  } while (0)

using namespace planner;

// Runs choose_tile and checks the whole tile at once: [m, n, k, staged, acc].
static bool expect_tile(int64_t M, int64_t N, int64_t K, int64_t elem, TileConfig c,
                        const Tile &want) {
  Tile t;
  std::string err;
  bool ok = choose_tile(M, N, K, elem, c, t, err) && t.m == want.m && t.n == want.n &&
            t.k == want.k && t.staged_bytes == want.staged_bytes &&
            t.acc_bytes == want.acc_bytes;
  if (!ok)
    std::printf("FAIL: [%lld,%lld,%lld] gave [%lld,%lld,%lld] staged %lld acc %lld (%s)\n",
                (long long)M, (long long)N, (long long)K, (long long)t.m, (long long)t.n,
                (long long)t.k, (long long)t.staged_bytes, (long long)t.acc_bytes, err.c_str());
  return ok;
}

static bool is_pow2(int64_t x) { return x > 0 && (x & (x - 1)) == 0; }

int main() {
  // The worked examples from docs/tiling-design.md.
  CHECK(expect_tile(8, 32, 10, 4, {}, {8, 32, 16, 5120, 1024}));
  CHECK(expect_tile(1024, 1024, 1024, 4, {}, {64, 128, 32, 49152, 32768}));

  // The limits of the simulated NPU of docs/npu-design.md (T67): 3 MiB of SRAM split into
  // 1 MiB of staged slices and two 1 MiB accumulators (C is double buffered). The tiles below
  // are the ones that note quotes; T70 must get the same ones from the pass.
  {
    TileConfig npu;
    npu.budget = 1048576;
    npu.acc_budget = 1048576;
    npu.min_tile = 32;
    CHECK(expect_tile(64, 64, 64, 4, npu, {64, 64, 64, 65536, 16384}));
    CHECK(expect_tile(256, 256, 256, 4, npu, {256, 256, 256, 1048576, 262144}));
    CHECK(expect_tile(512, 512, 512, 4, npu, {512, 512, 32, 262144, 1048576}));
    CHECK(expect_tile(4096, 4096, 4096, 4, npu, {512, 512, 32, 262144, 1048576}));
    CHECK(expect_tile(100, 10, 784, 4, npu, {128, 16, 32, 36864, 8192}));
    CHECK(expect_tile(256, 1000, 512, 4, npu, {256, 1024, 32, 327680, 1048576}));
    // Whatever the tile function picks, its staged slices and two accumulators fit in the SRAM.
    std::mt19937_64 npu_rng(7);
    for (int i = 0; i < 2000; ++i) {
      int64_t M = 1 + npu_rng() % 5000, N = 1 + npu_rng() % 5000, K = 1 + npu_rng() % 5000;
      Tile t;
      std::string e;
      CHECK(choose_tile(M, N, K, 4, npu, t, e));
      CHECK(t.staged_bytes + 2 * t.acc_bytes <= 3 * 1024 * 1024);
    }
  }
  CHECK(expect_tile(1024, 1024, 1024, 2, {}, {128, 128, 32, 32768, 65536}));
  CHECK(expect_tile(1, 4096, 4096, 4, {}, {1, 128, 32, 33024, 512}));
  TileConfig ragged;
  ragged.budget = 8192, ragged.acc_budget = 4096;
  CHECK(expect_tile(100, 70, 50, 4, ragged, {16, 16, 32, 8192, 1024}));
  ragged.budget = 4096;
  CHECK(expect_tile(100, 70, 50, 4, ragged, {16, 16, 16, 4096, 1024}));

  // The whole problem fits, so K is not split even though it is above kstep: [16, 16, 128].
  CHECK(expect_tile(10, 12, 100, 4, {}, {16, 16, 128, 2 * 4 * (16 * 128 + 128 * 16), 1024}));

  // Failure names the smallest tile and what it needs.
  TileConfig tiny;
  tiny.budget = 100;
  Tile t;
  std::string err;
  CHECK(!choose_tile(64, 64, 64, 4, tiny, t, err));
  CHECK(err.find("[16, 16, 16] needs 4096 bytes of staged memory (budget 100)") != std::string::npos);
  CHECK(err.find("1024 bytes of accumulator (limit 65536)") != std::string::npos);
  // The accumulator limit alone can also make it fail.
  TileConfig acc;
  acc.acc_budget = 100;
  CHECK(!choose_tile(64, 64, 64, 4, acc, t, err));

  // Budget exactly at the staged bytes of the answer works; one byte less shrinks the tile.
  TileConfig exact;
  exact.budget = 49152;
  CHECK(expect_tile(1024, 1024, 1024, 4, exact, {64, 128, 32, 49152, 32768}));
  exact.budget = 49151;
  CHECK(expect_tile(1024, 1024, 1024, 4, exact, {64, 64, 32, 32768, 16384}));

  // Bad inputs are errors, not tiles.
  CHECK(!choose_tile(0, 8, 8, 4, {}, t, err));
  CHECK(!choose_tile(8, 8, 8, 0, {}, t, err));
  CHECK(!choose_tile(1 << 25, 8, 8, 4, {}, t, err));
  TileConfig bad;
  bad.stages = 0;
  CHECK(!choose_tile(8, 8, 8, 4, bad, t, err));
  bad = TileConfig();
  bad.kstep = 48;  // not a power of two
  CHECK(!choose_tile(8, 8, 8, 4, bad, t, err));

  // Edge cases: dimensions of 1, and stages = 1 allows bigger tiles than stages = 2.
  CHECK(expect_tile(1, 1, 1, 4, {}, {1, 1, 1, 8 * (1 + 1), 4}));
  TileConfig one;
  one.stages = 1;
  Tile a, b;
  CHECK(choose_tile(1024, 1024, 1024, 4, one, a, err));
  CHECK(choose_tile(1024, 1024, 1024, 4, {}, b, err));
  CHECK(a.m * a.n > b.m * b.n);

  // Invariants T1 to T8 on random shapes and budgets.
  std::mt19937 rng(7);  // fixed seed
  auto pick = [&](int64_t lo, int64_t hi) {
    return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
  };
  int failed_fits = 0, tried = 0, whole = 0;
  for (int i = 0; i < 3000; ++i) {
    // Half the shapes are small, so the whole-problem case (T5) is exercised too.
    int64_t hi = i % 2 ? 64 : 3000;
    int64_t M = pick(1, hi), N = pick(1, hi), K = pick(1, hi);
    int64_t elem = pick(0, 1) ? 2 : 4;
    TileConfig c;
    c.budget = pick(256, 200000);
    c.acc_budget = pick(256, 200000);
    c.stages = pick(1, 3);
    ++tried;

    Tile t1;
    std::string e1;
    bool ok = choose_tile(M, N, K, elem, c, t1, e1);
    // T7: determinism.
    Tile t2;
    std::string e2;
    CHECK(choose_tile(M, N, K, elem, c, t2, e2) == ok && t1.m == t2.m && t1.n == t2.n &&
          t1.k == t2.k && e1 == e2);

    // T8: failure exactly when the smallest tile is invalid.
    int64_t fm = std::min<int64_t>(16, next_pow2(M)), fn = std::min<int64_t>(16, next_pow2(N)),
            fk = std::min<int64_t>(16, next_pow2(K));
    bool smallest_ok = c.stages * elem * (fm * fk + fk * fn) <= c.budget &&
                       4 * fm * fn <= c.acc_budget;
    CHECK(ok == smallest_ok);
    if (!ok) {
      ++failed_fits;
      CHECK(e1.find("[" + std::to_string(fm) + ", " + std::to_string(fn) + ", " +
                    std::to_string(fk) + "]") != std::string::npos);
      continue;
    }

    // T2: both budgets hold. T3: powers of two. T4: bounds.
    CHECK(t1.staged_bytes <= c.budget && t1.acc_bytes <= c.acc_budget);
    CHECK(t1.staged_bytes == c.stages * elem * (t1.m * t1.k + t1.k * t1.n));
    CHECK(is_pow2(t1.m) && is_pow2(t1.n) && is_pow2(t1.k));
    CHECK(t1.m >= fm && t1.n >= fn && t1.k >= fk);
    CHECK(t1.m <= next_pow2(M) && t1.n <= next_pow2(N) && t1.k <= next_pow2(K));

    // T1: the valid extents of the tiles on each axis add up to exactly the dimension.
    for (auto [dim, tile] : {std::pair<int64_t, int64_t>{M, t1.m}, {N, t1.n}, {K, t1.k}}) {
      int64_t count = (dim + tile - 1) / tile, covered = 0;
      for (int64_t j = 0; j < count; ++j) {
        int64_t extent = std::min(tile, dim - j * tile);
        CHECK(extent >= 1);
        covered += extent;
      }
      CHECK(covered == dim);
    }

    // T5: if the whole problem fits, it is one tile.
    int64_t pm = next_pow2(M), pn = next_pow2(N), pk = next_pow2(K);
    if (c.stages * elem * (pm * pk + pk * pn) <= c.budget && 4 * pm * pn <= c.acc_budget) {
      CHECK(t1.m == pm && t1.n == pn && t1.k == pk);
      ++whole;
    }

    // T6: a larger budget never gives a smaller output tile.
    for (int which = 0; which < 2; ++which) {
      TileConfig bigger = c;
      (which ? bigger.acc_budget : bigger.budget) *= 2;
      Tile tb;
      std::string eb;
      CHECK(choose_tile(M, N, K, elem, bigger, tb, eb));
      CHECK(tb.m * tb.n >= t1.m * t1.n);
    }
  }
  std::printf("%d random shapes, %d of them too small for any tile, %d fitted whole\n", tried,
              failed_fits, whole);

  std::printf(failures ? "%d failure(s)\n" : "all tile tests passed\n", failures);
  return failures ? 1 : 0;
}
