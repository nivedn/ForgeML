#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace planner {

// Limits for one tile, see docs/tiling-design.md (decisions D2 and D3).
struct TileConfig {
  int64_t budget = 49152;      // staged slices, e.g. GPU shared memory per block
  int64_t acc_budget = 65536;  // fp32 accumulator tile, e.g. registers
  int64_t stages = 2;          // slices kept in flight (double buffering)
  int64_t kstep = 32;          // K step used once the whole K does not fit; power of two
  int64_t min_tile = 16;       // smallest tile edge, except for tiny dimensions; power of two
};

struct Tile {
  int64_t m = 0, n = 0, k = 0;  // powers of two
  int64_t staged_bytes = 0;     // stages * elem * (m*k + k*n)
  int64_t acc_bytes = 0;        // 4 * m * n
};

// Smallest power of two >= x, for x >= 1.
inline int64_t next_pow2(int64_t x) {
  int64_t p = 1;
  while (p < x)
    p *= 2;
  return p;
}

// Picks a tile for an [M,K] x [K,N] product (M includes any leading batch dimensions).
// Returns false and sets `error` for bad inputs, or when even the smallest tile is over budget.
bool choose_tile(int64_t M, int64_t N, int64_t K, int64_t elem_bytes, const TileConfig &config,
                 Tile &out, std::string &error);

// One piece of an axis: positions [start, start + extent).
struct Span {
  int64_t start, extent;
};

// Cuts [0, dim) into pieces of `tile`; the last piece is shorter when `tile` does not divide
// `dim`. Returns nothing for dim < 1 or tile < 1. This is the split a lowering loops over.
std::vector<Span> split_axis(int64_t dim, int64_t tile);

}  // namespace planner
