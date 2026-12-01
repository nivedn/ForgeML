// RUN: forge-opt %s --convert-forge-to-linalg --forge-apply-tiling --split-input-file | FileCheck %s
// Running it twice changes nothing more: the loops are made once.
// RUN: forge-opt %s --convert-forge-to-linalg --forge-apply-tiling --forge-apply-tiling --split-input-file | FileCheck %s

// Loop bounds and remainders of --forge-apply-tiling, case by case. A tile [Tm, Tn, Tk] on an
// M x N x K matmul makes one loop for every dimension its tile does not already cover, nested M
// outside N outside K, each `from 0 to <dimension> step <tile>`. When the tile does not divide the
// dimension, the last tile has `min(tile, dimension - i)` elements, an affine.min with the map
// `(d0) -> (-d0 + dimension, tile)`; when it divides, there is no such map at all.
// The same table is checked against the emitted IR, numerically summed, in python/tests/test_tiling_coverage.py.

// All three dimensions divide: no remainder map anywhere, and the slices inside the loops are static.
// CHECK-LABEL: func.func @divisible
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C48:.*]] = arith.constant 48 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C48]] step %[[C16]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C48]] step %[[C16]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C48]] step %[[C16]]
// CHECK-NOT: affine.min
// CHECK: linalg.matmul
func.func @divisible(%x: tensor<48x48xf32>, %w: tensor<48x48xf32>) -> tensor<48x48xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 16, 16, 16>} : (tensor<48x48xf32>, tensor<48x48xf32>) -> tensor<48x48xf32>
  return %0 : tensor<48x48xf32>
}

// -----

// 40 = 2 x 16 + 8 on M and K, 48 = 3 x 16 on N: a remainder map for M and K, none for N.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 40, 16)>
// CHECK-LABEL: func.func @ragged_m_and_k
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C40:.*]] = arith.constant 40 : index
// CHECK-DAG: %[[C48:.*]] = arith.constant 48 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C48]] step %[[C16]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: linalg.matmul
func.func @ragged_m_and_k(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>) -> tensor<40x48xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 16, 16, 16>} : (tensor<40x40xf32>, tensor<40x48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// Odd sizes and odd tiles: three loops, three different remainder maps.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 7, 3)>
// CHECK-DAG: #[[R1:.*]] = affine_map<(d0) -> (-d0 + 11, 5)>
// CHECK-DAG: #[[R2:.*]] = affine_map<(d0) -> (-d0 + 9, 4)>
// CHECK-LABEL: func.func @ragged_everything
// CHECK-DAG: %[[C3:.*]] = arith.constant 3 : index
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG: %[[C5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[C7:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[C9:.*]] = arith.constant 9 : index
// CHECK-DAG: %[[C11:.*]] = arith.constant 11 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C7]] step %[[C3]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C11]] step %[[C5]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: affine.min #[[R1]](%{{.*}})
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C9]] step %[[C4]]
// CHECK: affine.min #[[R2]](%{{.*}})
// CHECK: linalg.matmul
func.func @ragged_everything(%x: tensor<7x9xf32>, %w: tensor<9x11xf32>) -> tensor<7x11xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 3, 5, 4>} : (tensor<7x9xf32>, tensor<9x11xf32>) -> tensor<7x11xf32>
  return %0 : tensor<7x11xf32>
}

// -----

// Only K is cut: 50 = 32 + 18.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 50, 32)>
// CHECK-LABEL: func.func @only_k_ragged
// CHECK-DAG: %[[C32:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[C50:.*]] = arith.constant 50 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C50]] step %[[C32]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: linalg.matmul
func.func @only_k_ragged(%x: tensor<40x50xf32>, %w: tensor<50x48xf32>) -> tensor<40x48xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 40, 48, 32>} : (tensor<40x50xf32>, tensor<50x48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// M and N divide (40 / 8, 64 / 32), K does not (50 / 32): only K gets a remainder map.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 50, 32)>
// CHECK-LABEL: func.func @mixed
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[C32:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[C40:.*]] = arith.constant 40 : index
// CHECK-DAG: %[[C50:.*]] = arith.constant 50 : index
// CHECK-DAG: %[[C64:.*]] = arith.constant 64 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C8]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C64]] step %[[C32]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C50]] step %[[C32]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: linalg.matmul
func.func @mixed(%x: tensor<40x50xf32>, %w: tensor<50x64xf32>) -> tensor<40x64xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 32, 32>} : (tensor<40x50xf32>, tensor<50x64xf32>) -> tensor<40x64xf32>
  return %0 : tensor<40x64xf32>
}

// -----

// Only M is cut, and it divides.
// CHECK-LABEL: func.func @m_only_divisible
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[C40:.*]] = arith.constant 40 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C8]]
// CHECK-NOT: affine.min
// CHECK: linalg.matmul
func.func @m_only_divisible(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>) -> tensor<40x48xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 48, 40>} : (tensor<40x40xf32>, tensor<40x48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// Only M is cut, and it does not divide: 40 = 2 x 16 + 8.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 40, 16)>
// CHECK-LABEL: func.func @m_only_ragged
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C40:.*]] = arith.constant 40 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: linalg.matmul
func.func @m_only_ragged(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>) -> tensor<40x48xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 16, 48, 40>} : (tensor<40x40xf32>, tensor<40x48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// Only N is cut: 50 = 3 x 16 + 2.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 50, 16)>
// CHECK-LABEL: func.func @n_only_ragged
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C50:.*]] = arith.constant 50 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C50]] step %[[C16]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: linalg.matmul
func.func @n_only_ragged(%x: tensor<40x40xf32>, %w: tensor<40x50xf32>) -> tensor<40x50xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 40, 16, 40>} : (tensor<40x40xf32>, tensor<40x50xf32>) -> tensor<40x50xf32>
  return %0 : tensor<40x50xf32>
}

// -----

// A tile of 64 in 100 rows: one full tile and a partial one of 36.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 100, 64)>
// CHECK-LABEL: func.func @big_tile_one_cut
// CHECK-DAG: %[[C64:.*]] = arith.constant 64 : index
// CHECK-DAG: %[[C100:.*]] = arith.constant 100 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C100]] step %[[C64]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: linalg.matmul
func.func @big_tile_one_cut(%x: tensor<100x8xf32>, %w: tensor<8x8xf32>) -> tensor<100x8xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 64, 8, 8>} : (tensor<100x8xf32>, tensor<8x8xf32>) -> tensor<100x8xf32>
  return %0 : tensor<100x8xf32>
}

// -----

// Tiles of one: a loop of 3, 2 and 2 iterations, nothing left over.
// CHECK-LABEL: func.func @unit_tiles
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[C3:.*]] = arith.constant 3 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C3]] step %[[C1]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C2]] step %[[C1]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C2]] step %[[C1]]
// CHECK-NOT: affine.min
// CHECK: linalg.matmul
func.func @unit_tiles(%x: tensor<3x2xf32>, %w: tensor<2x2xf32>) -> tensor<3x2xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 1, 1, 1>} : (tensor<3x2xf32>, tensor<2x2xf32>) -> tensor<3x2xf32>
  return %0 : tensor<3x2xf32>
}

// -----

// M and K are smaller than their tile and get no loop; N is cut.
// CHECK-DAG: #[[R0:.*]] = affine_map<(d0) -> (-d0 + 40, 16)>
// CHECK-LABEL: func.func @tile_bigger_than_dim_in_some
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C40:.*]] = arith.constant 40 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// CHECK: affine.min #[[R0]](%{{.*}})
// CHECK: linalg.matmul
func.func @tile_bigger_than_dim_in_some(%x: tensor<6x10xf32>, %w: tensor<10x40xf32>) -> tensor<6x40xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 16, 16, 16>} : (tensor<6x10xf32>, tensor<10x40xf32>) -> tensor<6x40xf32>
  return %0 : tensor<6x40xf32>
}

// -----

// A tile that is exactly the problem: no loop at all.
// CHECK-LABEL: func.func @tile_equals_problem
// CHECK-NOT: scf.for
// CHECK-NOT: affine.min
// CHECK: linalg.matmul
func.func @tile_equals_problem(%x: tensor<8x10xf32>, %w: tensor<10x16xf32>) -> tensor<8x16xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 16, 10>} : (tensor<8x10xf32>, tensor<10x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

// A tile bigger than the problem in every dimension: no loop at all.
// CHECK-LABEL: func.func @tile_bigger_than_problem
// CHECK-NOT: scf.for
// CHECK-NOT: affine.min
// CHECK: linalg.matmul
func.func @tile_bigger_than_problem(%x: tensor<8x10xf32>, %w: tensor<10x16xf32>) -> tensor<8x16xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 64, 64, 64>} : (tensor<8x10xf32>, tensor<10x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
