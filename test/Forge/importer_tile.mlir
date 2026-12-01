// Tiling on real importer output (see Inputs/). Expected tiles are worked out by hand: the
// whole problem fits the default budget, so each tile is the problem rounded up to powers of two.

// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-tile | FileCheck %s --check-prefix=UNFUSED
// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-fuse --forge-tile | FileCheck %s --check-prefix=FUSED
// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-fuse --forge-tile --forge-memory-plan=alignment=1 | FileCheck %s --check-prefix=BOTH

// Layer 1 is 8 x 10 times 10 x 16, layer 2 is 8 x 16 times 16 x 4. Before fusion the matmuls carry the tiles.
// UNFUSED: forge.matmul %arg0, {{.*}} {forge.tile = array<i64: 8, 16, 16>, forge.tile_bytes = array<i64: 3072, 512>}
// UNFUSED: forge.matmul {{.*}} {forge.tile = array<i64: 8, 4, 16>, forge.tile_bytes = array<i64: 1536, 128>}
// UNFUSED-NOT: forge.tile

// After fusion the same two tiles sit on the linears, and the relu flag is kept.
// FUSED: forge.linear %arg0, {{.*}} {forge.tile = array<i64: 8, 16, 16>, forge.tile_bytes = array<i64: 3072, 512>, relu}
// FUSED: forge.linear {{.*}} {forge.tile = array<i64: 8, 4, 16>, forge.tile_bytes = array<i64: 1536, 128>}

// Tiling and memory planning write different attributes and do not disturb each other.
// BOTH: forge.linear %arg0, {{.*}} {forge.offset = 640 : i64, forge.size = 512 : i64, forge.tile = array<i64: 8, 16, 16>, forge.tile_bytes = array<i64: 3072, 512>, relu}
