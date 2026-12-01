// End to end on real importer output (see Inputs/): --forge-pipeline is fuse, tile, then plan.

// The named pipeline gives exactly what the three passes give one after another.
// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-pipeline > %t.pipeline
// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-im2col --forge-fuse --forge-tile --forge-memory-plan > %t.explicit
// RUN: diff %t.pipeline %t.explicit

// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-pipeline=alignment=1 | FileCheck %s --check-prefix=LAYERS
// RUN: forge-opt %S/Inputs/two_output.mlir --forge-pipeline=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=ALIGN1
// RUN: forge-opt %S/Inputs/two_output.mlir --forge-pipeline --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=ALIGN64
// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-pipeline="alignment=1 stages=1" | FileCheck %s --check-prefix=STAGES
// RUN: not forge-opt %S/Inputs/two_layer.mlir --forge-pipeline=budget=100 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=FAIL
// RUN: not forge-opt %S/Inputs/two_layer.mlir --forge-pipeline=acc-budget=100 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=FAILACC

// Both layers fused, each with its tile, and each with its offset in the 1152-byte arena.
// LAYERS: forge.arena_alignment = 1 : i64, forge.arena_size = 1152 : i64
// LAYERS: forge.transpose {{.*}} {forge.offset = 0 : i64, forge.size = 640 : i64}
// LAYERS: forge.linear %arg0, {{.*}} {forge.offset = 640 : i64, forge.size = 512 : i64, forge.tile = array<i64: 8, 16, 16>, forge.tile_bytes = array<i64: 3072, 512>, relu}
// LAYERS: forge.transpose {{.*}} {forge.offset = 0 : i64, forge.size = 256 : i64}
// LAYERS: forge.linear {{.*}} {forge.offset = 256 : i64, forge.size = 128 : i64, forge.tile = array<i64: 8, 4, 16>, forge.tile_bytes = array<i64: 1536, 128>}
// LAYERS-NOT: forge.matmul
// LAYERS-NOT: forge.add
// LAYERS-NOT: forge.relu

// The alignment option reaches the memory planner: a 160-byte buffer takes 160 bytes at
// alignment 1 and 192 at the default of 64.
// ALIGN1: arena 288 bytes
// ALIGN64: arena 320 bytes

// The stages option reaches the tile pass: one stage halves the staged bytes of the first layer.
// STAGES: forge.linear %arg0, {{.*}} forge.tile = array<i64: 8, 16, 16>, forge.tile_bytes = array<i64: 1536, 512>

// A tile budget that nothing fits stops the pipeline with the tile error, and planning never runs.
// FAIL: no tile fits
// FAIL-NOT: arena

// The acc-budget option reaches the tile pass too.
// FAILACC: no tile fits
// FAILACC-SAME: (limit 100)
