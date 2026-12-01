// T29: the tiles of a chosen tile size cover the whole M x N x K iteration space exactly once.
#include <cstdio>
#include <random>
#include <vector>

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

// Visits every tile of an M x N x K space cut by [tm, tn, tk] and counts how many tiles
// cover each point. Returns the number of tiles, or -1 if a tile leaves the space.
static int64_t cover(int64_t M, int64_t N, int64_t K, int64_t tm, int64_t tn, int64_t tk,
                     std::vector<int> &hits) {
  hits.assign(M * N * K, 0);
  int64_t tiles = 0;
  for (Span m : split_axis(M, tm))
    for (Span n : split_axis(N, tn))
      for (Span k : split_axis(K, tk)) {
        ++tiles;
        if (m.start + m.extent > M || n.start + n.extent > N || k.start + k.extent > K)
          return -1;
        for (int64_t i = 0; i < m.extent; ++i)
          for (int64_t j = 0; j < n.extent; ++j)
            for (int64_t l = 0; l < k.extent; ++l)
              ++hits[((m.start + i) * N + (n.start + j)) * K + (k.start + l)];
      }
  return tiles;
}

static bool exactly_once(const std::vector<int> &hits) {
  for (int h : hits)
    if (h != 1)
      return false;
  return true;
}

int main() {
  // The ragged example from docs/tiling-design.md: 100 split by 16 is 6 full pieces and a 4.
  std::vector<Span> s = split_axis(100, 16);
  CHECK(s.size() == 7 && s[0].start == 0 && s[0].extent == 16 && s[6].start == 96 &&
        s[6].extent == 4);
  s = split_axis(70, 16);
  CHECK(s.size() == 5 && s[4].start == 64 && s[4].extent == 6);
  s = split_axis(50, 32);
  CHECK(s.size() == 2 && s[1].start == 32 && s[1].extent == 18);

  // A tile that divides the dimension gives equal pieces; a tile bigger than it gives one piece.
  s = split_axis(64, 16);
  CHECK(s.size() == 4 && s[3].start == 48 && s[3].extent == 16);
  s = split_axis(5, 8);
  CHECK(s.size() == 1 && s[0].start == 0 && s[0].extent == 5);
  s = split_axis(1, 1);
  CHECK(s.size() == 1 && s[0].extent == 1);

  // Nothing to split, or nothing to split by.
  CHECK(split_axis(0, 16).empty());
  CHECK(split_axis(16, 0).empty());
  CHECK(split_axis(-3, 16).empty());

  std::mt19937 rng(11);  // fixed seed
  auto pick = [&](int64_t lo, int64_t hi) {
    return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
  };

  // Every axis split: starts at 0, pieces touch, nothing overlaps, extents add up to dim,
  // and only the last piece may be shorter than the tile.
  for (int i = 0; i < 2000; ++i) {
    int64_t dim = pick(1, 3000), tile = pick(1, 4000);
    std::vector<Span> parts = split_axis(dim, tile);
    CHECK(!parts.empty() && parts[0].start == 0);
    int64_t covered = 0;
    for (size_t p = 0; p < parts.size(); ++p) {
      CHECK(parts[p].extent >= 1 && parts[p].extent <= tile);
      if (p + 1 < parts.size())
        CHECK(parts[p].extent == tile && parts[p + 1].start == parts[p].start + parts[p].extent);
      covered += parts[p].extent;
    }
    CHECK(covered == dim);
  }

  // The 3-D check, brute force: every point of the space is covered by exactly one tile.
  // Arbitrary tile sizes first (the split must not depend on powers of two) ...
  std::vector<int> hits;
  for (int i = 0; i < 200; ++i) {
    int64_t M = pick(1, 40), N = pick(1, 40), K = pick(1, 40);
    int64_t tm = pick(1, 50), tn = pick(1, 50), tk = pick(1, 50);
    int64_t tiles = cover(M, N, K, tm, tn, tk, hits);
    CHECK(tiles == ((M + tm - 1) / tm) * ((N + tn - 1) / tn) * ((K + tk - 1) / tk));
    CHECK(exactly_once(hits));
  }

  // ... then the tiles choose_tile really returns, for random shapes and budgets.
  int checked = 0;
  for (int i = 0; i < 600; ++i) {
    int64_t M = pick(1, 70), N = pick(1, 70), K = pick(1, 70);
    TileConfig c;
    c.budget = pick(256, 20000);
    c.acc_budget = pick(256, 20000);
    c.stages = pick(1, 3);
    Tile t;
    std::string err;
    if (!choose_tile(M, N, K, pick(0, 1) ? 2 : 4, c, t, err))
      continue;
    ++checked;
    int64_t tiles = cover(M, N, K, t.m, t.n, t.k, hits);
    CHECK(tiles >= 1);
    CHECK(exactly_once(hits));
  }
  std::printf("%d chosen tilings checked point by point\n", checked);

  std::printf(failures ? "%d failure(s)\n" : "all tile cover tests passed\n", failures);
  return failures ? 1 : 0;
}
