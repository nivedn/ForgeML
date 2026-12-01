// RUN: forge-opt %s --forge-tile --split-input-file | FileCheck %s
// Running it twice must change nothing more.
// RUN: forge-opt %s --forge-tile --forge-tile --split-input-file | FileCheck %s
// RUN: forge-opt %s --forge-tile="budget=4096 acc-budget=4096" --split-input-file | FileCheck %s --check-prefix=SMALL
// RUN: forge-opt %s --forge-tile=stages=1 --split-input-file | FileCheck %s --check-prefix=ONESTAGE
// RUN: forge-opt %s --forge-tile=acc-budget=16384 --split-input-file | FileCheck %s --check-prefix=ACC

// The whole problem fits the budget, so it is one tile. K = 10 is padded up to 16.
// CHECK-LABEL: func.func @small_linear
// CHECK: forge.linear {{.*}} {forge.tile = array<i64: 8, 32, 16>, forge.tile_bytes = array<i64: 5120, 1024>}
func.func @small_linear(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<8x32xf32> {
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  return %0 : tensor<8x32xf32>
}

// -----

// A big f32 matmul is split: the staged slices fill the 48 KiB budget exactly.
// CHECK-LABEL: func.func @big_matmul
// CHECK: forge.matmul {{.*}} {forge.tile = array<i64: 64, 128, 32>, forge.tile_bytes = array<i64: 49152, 32768>}
func.func @big_matmul(%x: tensor<1024x1024xf32>, %w: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %0 = forge.matmul %x, %w : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
  return %0 : tensor<1024x1024xf32>
}

// One stage instead of two halves the staged bytes, so M can stay at 128.
// ONESTAGE-LABEL: func.func @big_matmul(
// ONESTAGE-NEXT: forge.matmul {{.*}} {forge.tile = array<i64: 128, 128, 32>, forge.tile_bytes = array<i64: 32768, 65536>}
// A 16 KiB accumulator limit forces a 64 x 64 output tile.
// ACC-LABEL: func.func @big_matmul(
// ACC-NEXT: forge.matmul {{.*}} {forge.tile = array<i64: 64, 64, 32>, forge.tile_bytes = array<i64: 32768, 16384>}

// -----

// Half precision halves the slices, so the tile doubles along M: 128 x 128 x 32.
// CHECK-LABEL: func.func @big_matmul_f16
// CHECK: forge.matmul {{.*}} {forge.tile = array<i64: 128, 128, 32>, forge.tile_bytes = array<i64: 32768, 65536>}
func.func @big_matmul_f16(%x: tensor<1024x1024xf16>, %w: tensor<1024x1024xf16>) -> tensor<1024x1024xf16> {
  %0 = forge.matmul %x, %w : (tensor<1024x1024xf16>, tensor<1024x1024xf16>) -> tensor<1024x1024xf16>
  return %0 : tensor<1024x1024xf16>
}

// -----

// A leading batch dimension folds into M: 4 x 8 = 32 rows.
// CHECK-LABEL: func.func @batched
// CHECK: forge.linear {{.*}} {forge.tile = array<i64: 32, 32, 16>, forge.tile_bytes = array<i64: 8192, 4096>}
func.func @batched(%x: tensor<4x8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<4x8x32xf32> {
  %0 = forge.linear %x, %w, %b : (tensor<4x8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<4x8x32xf32>
  return %0 : tensor<4x8x32xf32>
}

// -----

// Ragged shape (100 x 50 times 50 x 70). Padded to powers of two it would be 128 x 128 x 64,
// which needs 131072 staged bytes, so even the default budget splits it. With a 4 KiB
// budget it is cut down to 16 x 16 x 16 tiles.
// CHECK-LABEL: func.func @ragged
// CHECK: forge.matmul {{.*}} {forge.tile = array<i64: 64, 128, 32>, forge.tile_bytes = array<i64: 49152, 32768>}
// SMALL-LABEL: func.func @ragged
// SMALL: forge.matmul {{.*}} {forge.tile = array<i64: 16, 16, 16>, forge.tile_bytes = array<i64: 4096, 1024>}
func.func @ragged(%x: tensor<100x50xf32>, %w: tensor<50x70xf32>) -> tensor<100x70xf32> {
  %0 = forge.matmul %x, %w : (tensor<100x50xf32>, tensor<50x70xf32>) -> tensor<100x70xf32>
  return %0 : tensor<100x70xf32>
}

// -----

// Only matmul-like ops are tiled; add, relu and transpose are left alone.
// CHECK-LABEL: func.func @other_ops
// CHECK-NOT: forge.tile
func.func @other_ops(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %t = forge.transpose %x : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %a = forge.add %t, %x : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %r = forge.relu %a : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}
