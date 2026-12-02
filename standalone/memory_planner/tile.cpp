#include "tile.h"

#include <algorithm>
#include "log/forge_log.h"

namespace planner {

namespace {

bool is_pow2(int64_t x) { return x > 0 && (x & (x - 1)) == 0; }

Tile make_tile(int64_t m, int64_t n, int64_t k, int64_t elem, const TileConfig &c) {
  return {m, n, k, c.stages * elem * (m * k + k * n), 4 * m * n};
}

bool valid(const Tile &t, const TileConfig &c) {
  return t.staged_bytes <= c.budget && t.acc_bytes <= c.acc_budget;
}

}  // namespace

bool choose_tile(int64_t M, int64_t N, int64_t K, int64_t elem, const TileConfig &c, Tile &out,
                 std::string &error) {
  const int64_t kMaxDim = int64_t{1} << 24;  // keeps every product far from overflow
  if (M < 1 || N < 1 || K < 1 || M > kMaxDim || N > kMaxDim || K > kMaxDim) {
    error = "dimensions must be between 1 and 2^24";
    return false;
  }
  if (elem < 1 || c.budget < 1 || c.acc_budget < 1 || c.stages < 1 || !is_pow2(c.kstep) ||
      !is_pow2(c.min_tile)) {
    error = "element size, budgets and stages must be positive; kstep and min_tile powers of two";
    return false;
  }

  // Start from the whole problem; if it does not fit, stream K in steps of kstep.
  int64_t m = next_pow2(M), n = next_pow2(N), k = next_pow2(K);
  const int64_t fm = std::min(c.min_tile, m), fn = std::min(c.min_tile, n),
                fk = std::min(c.min_tile, k);
  Tile t = make_tile(m, n, k, elem, c);
  if (!valid(t, c)) {
    k = std::min(k, c.kstep);
    // Shrink the larger of M and N first (ties: M), K only when both are at their floor.
    while (!valid(t = make_tile(m, n, k, elem, c), c)) {
      if (m >= n && m > fm)
        m /= 2;
      else if (n > fn)
        n /= 2;
      else if (k > fk)
        k /= 2;
      else {
        error = "no tile fits: the smallest tile [" + std::to_string(m) + ", " + std::to_string(n) +
                ", " + std::to_string(k) + "] needs " + std::to_string(t.staged_bytes) +
                " bytes of staged memory (budget " + std::to_string(c.budget) + ") and " +
                std::to_string(t.acc_bytes) + " bytes of accumulator (limit " +
                std::to_string(c.acc_budget) + ")";
        return false;
      }
    }
  }
  out = t;
  FORGE_LOG(Debug, "tiler") << "M=" << M << " N=" << N << " K=" << K << " elem=" << elem << " -> " << t.m << "x" << t.n
                            << "x" << t.k << " staged_bytes=" << t.staged_bytes << " acc_bytes=" << t.acc_bytes;
  return true;
}

std::vector<Span> split_axis(int64_t dim, int64_t tile) {
  std::vector<Span> spans;
  if (dim < 1 || tile < 1)
    return spans;
  for (int64_t start = 0; start < dim; start += tile)
    spans.push_back({start, std::min(tile, dim - start)});
  return spans;
}

}  // namespace planner
