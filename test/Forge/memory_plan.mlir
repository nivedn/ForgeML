// RUN: forge-opt %s --split-input-file --forge-memory-plan=alignment=1 | FileCheck %s --check-prefix=A1
// RUN: forge-opt %s --split-input-file --forge-memory-plan | FileCheck %s --check-prefix=A64
// RUN: forge-opt %s --split-input-file --forge-memory-plan=alignment=1 --mlir-print-op-on-diagnostic=false --verify-diagnostics
// RUN: not forge-opt %s --forge-memory-plan=alignment=0 2>&1 | FileCheck %s --check-prefix=BADALIGN

// Sizes in bytes: A 400, B 200, C 100, D 400, E 400. A is read again by the last op,
// so it is alive the whole time. At op 4 A, D and E are alive: 1200 bytes, the lower bound.
// expected-remark@+1 {{arena 1200 bytes (no reuse 1500, lower bound 1200)}}
func.func @chain(%x: tensor<1x100xf32>) -> tensor<1x100xf32> {
  %w1 = forge.const dense<0.0> : tensor<100x50xf32>
  %w2 = forge.const dense<0.0> : tensor<50x25xf32>
  %w3 = forge.const dense<0.0> : tensor<25x100xf32>
  %a = forge.relu %x : tensor<1x100xf32>
  %b = forge.matmul %a, %w1 : (tensor<1x100xf32>, tensor<100x50xf32>) -> tensor<1x50xf32>
  %c = forge.matmul %b, %w2 : (tensor<1x50xf32>, tensor<50x25xf32>) -> tensor<1x25xf32>
  %d = forge.matmul %c, %w3 : (tensor<1x25xf32>, tensor<25x100xf32>) -> tensor<1x100xf32>
  %e = forge.add %d, %a : (tensor<1x100xf32>, tensor<1x100xf32>) -> tensor<1x100xf32>
  return %e : tensor<1x100xf32>
}

// A1-LABEL: func.func @chain
// A1-SAME: attributes {forge.arena_alignment = 1 : i64, forge.arena_size = 1200 : i64}
// Weights (forge.const) are not planned: no offset on them.
// A1-NOT: forge.const{{.*}}forge.offset
// A1: forge.relu %arg0 {forge.offset = 0 : i64, forge.size = 400 : i64}
// A1: forge.matmul {{.*}} {forge.offset = 400 : i64, forge.size = 200 : i64}
// A1: forge.matmul {{.*}} {forge.offset = 800 : i64, forge.size = 100 : i64}
// A1: forge.matmul {{.*}} {forge.offset = 400 : i64, forge.size = 400 : i64}
// A1: forge.add {{.*}} {forge.offset = 800 : i64, forge.size = 400 : i64}

// With the default alignment of 64 every size rounds up: 448, 256, 128, 448, 448.
// A64-LABEL: func.func @chain
// A64-SAME: attributes {forge.arena_alignment = 64 : i64, forge.arena_size = 1344 : i64}
// A64: forge.relu %arg0 {forge.offset = 0 : i64, forge.size = 400 : i64}
// A64: forge.matmul {{.*}} {forge.offset = 448 : i64, forge.size = 200 : i64}
// A64: forge.matmul {{.*}} {forge.offset = 896 : i64, forge.size = 100 : i64}
// A64: forge.matmul {{.*}} {forge.offset = 448 : i64, forge.size = 400 : i64}
// A64: forge.add {{.*}} {forge.offset = 896 : i64, forge.size = 400 : i64}

// -----

// Nothing to plan: an empty arena.
// expected-remark@+1 {{arena 0 bytes (no reuse 0, lower bound 0)}}
func.func @no_intermediates(%x: tensor<4xf32>) -> tensor<4xf32> {
  return %x : tensor<4xf32>
}

// A1-LABEL: func.func @no_intermediates
// A1-SAME: forge.arena_size = 0 : i64
// A64-LABEL: func.func @no_intermediates
// A64-SAME: forge.arena_size = 0 : i64

// -----

// A returned weight is external: it is not planned, so the arena holds only the relu.
// expected-remark@+1 {{arena 16 bytes (no reuse 16, lower bound 16)}}
func.func @returns_weight(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %w = forge.const dense<0.0> : tensor<4xf32>
  %a = forge.relu %x : tensor<4xf32>
  return %a, %w : tensor<4xf32>, tensor<4xf32>
}

// -----

// The fused op is a normal planned op: one 128-byte buffer instead of the three (matmul, add, relu) it replaces.
// expected-remark@+1 {{arena 128 bytes (no reuse 128, lower bound 128)}}
func.func @fused(%x: tensor<8x10xf32>, %w: tensor<10x4xf32>, %b: tensor<4xf32>) -> tensor<8x4xf32> {
  %0 = forge.linear %x, %w, %b {relu} : (tensor<8x10xf32>, tensor<10x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// A1-LABEL: func.func @fused
// A1-SAME: forge.arena_size = 128 : i64
// A64-LABEL: func.func @fused
// A64-SAME: forge.arena_size = 128 : i64

// BADALIGN: alignment must be at least 1
