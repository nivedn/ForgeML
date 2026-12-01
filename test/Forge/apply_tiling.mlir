// RUN: forge-opt %s --convert-forge-to-linalg --forge-apply-tiling --split-input-file | FileCheck %s
// Running it twice changes nothing more: the attribute is consumed.
// RUN: forge-opt %s --convert-forge-to-linalg --forge-apply-tiling --forge-apply-tiling --split-input-file | FileCheck %s

// A linear with a relu, 40 x 40 times 40 x 48, in 16 x 16 x 16 tiles: 3 x 3 x 3 tiles, the last
// ones partial (40 = 2 x 16 + 8). The loops over M and N go around everything; the loop over K
// goes around the matmul alone, and the relu runs on each finished tile after it.
// CHECK-LABEL: func.func @linear_relu
// CHECK-NOT: forge.tile
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tensor.extract_slice %{{.*}}[%{{.*}}, %{{.*}}] [%{{.*}}, 16]
// CHECK: scf.for
// CHECK: linalg.matmul {{.*}}ins(%{{.*}}, %{{.*}} : tensor<?x?xf32>, tensor<?x16xf32>)
// CHECK: scf.yield
// CHECK: }
// CHECK: linalg.generic
// CHECK: arith.maximumf
// CHECK: tensor.insert_slice
// CHECK: scf.yield
func.func @linear_relu(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>, %b: tensor<48xf32>) -> tensor<40x48xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 16, 16, 16>, forge.tile_bytes = array<i64: 4096, 1024>, relu} : (tensor<40x40xf32>, tensor<40x48xf32>, tensor<48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// Without a relu there is nothing after the K loop.
// CHECK-LABEL: func.func @linear_without_relu
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: linalg.matmul
// CHECK-NOT: arith.maximumf
func.func @linear_without_relu(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>, %b: tensor<48xf32>) -> tensor<40x48xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 16, 16, 16>, forge.tile_bytes = array<i64: 4096, 1024>} : (tensor<40x40xf32>, tensor<40x48xf32>, tensor<48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// A plain matmul, tiles that are not square (8 x 32 x 16): the steps of the loops are the tile
// sizes, M first, then N, then K.
// CHECK-LABEL: func.func @matmul_not_square
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[C32:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C40:.*]] = arith.constant 40 : index
// CHECK-DAG: %[[C64:.*]] = arith.constant 64 : index
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C8]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C64]] step %[[C32]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// CHECK: linalg.matmul
func.func @matmul_not_square(%x: tensor<40x40xf32>, %w: tensor<40x64xf32>) -> tensor<40x64xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 32, 16>} : (tensor<40x40xf32>, tensor<40x64xf32>) -> tensor<40x64xf32>
  return %0 : tensor<40x64xf32>
}

// -----

// A tile as big as the dimension needs no loop: here M fits in one tile, so only N and K loop.
// CHECK-LABEL: func.func @whole_m
// CHECK-NOT: forge.tile
// CHECK: scf.for
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: linalg.matmul
func.func @whole_m(%x: tensor<8x40xf32>, %w: tensor<40x48xf32>) -> tensor<8x48xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 16, 16>} : (tensor<8x40xf32>, tensor<40x48xf32>) -> tensor<8x48xf32>
  return %0 : tensor<8x48xf32>
}

// -----

// Only K is split: one loop, around the matmul.
// CHECK-LABEL: func.func @only_k
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: linalg.matmul
func.func @only_k(%x: tensor<8x40xf32>, %w: tensor<40x16xf32>) -> tensor<8x16xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 16, 16>} : (tensor<8x40xf32>, tensor<40x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

// A tile that covers the whole problem gives no loops, and the attribute is still removed.
// CHECK-LABEL: func.func @one_tile
// CHECK-NOT: scf.for
// CHECK-NOT: forge.tile
// CHECK: linalg.matmul {{.*}}ins(%arg0, %arg1 : tensor<8x10xf32>, tensor<10x32xf32>)
func.func @one_tile(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>) -> tensor<8x32xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 32, 16>} : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  return %0 : tensor<8x32xf32>
}

// -----

// A matmul with no tile attribute is left alone.
// CHECK-LABEL: func.func @no_tile
// CHECK-NOT: scf.for
// CHECK: linalg.matmul {{.*}}ins(%arg0, %arg1 : tensor<40x40xf32>, tensor<40x48xf32>)
func.func @no_tile(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>) -> tensor<40x48xf32> {
  %0 = forge.matmul %x, %w : (tensor<40x40xf32>, tensor<40x48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// A matmul followed by a separate add (which reads a second operand, a bias) is not an
// elementwise epilogue of the tile: the loops cover the matmul, and the add runs after them.
// CHECK-LABEL: func.func @matmul_then_add
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: linalg.matmul
// CHECK: scf.yield
// CHECK: scf.yield
// CHECK: scf.yield
// CHECK: linalg.generic {{.*}} ins(%{{.*}}, %arg2
// CHECK: arith.addf
func.func @matmul_then_add(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>, %b: tensor<48xf32>) -> tensor<40x48xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 16, 16, 16>} : (tensor<40x40xf32>, tensor<40x48xf32>) -> tensor<40x48xf32>
  %1 = forge.add %0, %b : (tensor<40x48xf32>, tensor<48xf32>) -> tensor<40x48xf32>
  return %1 : tensor<40x48xf32>
}

// -----

// The transposed weight is a producer of the matmul's input, not of its result. It stays outside
// the loops: fused, it would be transposed again for every tile.
// CHECK-LABEL: func.func @weight_transpose_stays_outside
// CHECK: linalg.transpose
// CHECK: scf.for
// CHECK-NOT: linalg.transpose
// CHECK: linalg.matmul
func.func @weight_transpose_stays_outside(%x: tensor<40x40xf32>, %w: tensor<48x40xf32>) -> tensor<40x48xf32> {
  %wt = forge.transpose %w : (tensor<48x40xf32>) -> tensor<40x48xf32>
  %0 = forge.matmul %x, %wt {forge.tile = array<i64: 16, 16, 16>} : (tensor<40x40xf32>, tensor<40x48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// A convolution after the im2col rewrite: the im2col matrix and the transposed weight feed the
// matmul. They are computed once, before the loops. Fused into them, the weight would be
// transposed again for every tile of rows. The bias, which the matmul accumulates onto, is
// copied into each tile inside the loop instead.
// CHECK-LABEL: func.func @producers_of_inputs_stay_outside
// CHECK: linalg.index 0
// CHECK: tensor.extract %
// CHECK: linalg.transpose
// CHECK: scf.for
// CHECK-NOT: tensor.extract %
// CHECK-NOT: linalg.transpose
// CHECK: linalg.broadcast
// CHECK: scf.for
// CHECK: linalg.matmul
func.func @producers_of_inputs_stay_outside(%x: tensor<1x3x16x16xf32>, %w: tensor<8x3x3x3xf32>, %b: tensor<8xf32>) -> tensor<256x8xf32> {
  %cols = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x16x16xf32>) -> tensor<256x27xf32>
  %flat = forge.reshape %w : (tensor<8x3x3x3xf32>) -> tensor<8x27xf32>
  %wt = forge.transpose %flat : (tensor<8x27xf32>) -> tensor<27x8xf32>
  %0 = forge.linear %cols, %wt, %b {forge.tile = array<i64: 16, 8, 16>, forge.tile_bytes = array<i64: 1, 2>} : (tensor<256x27xf32>, tensor<27x8xf32>, tensor<8xf32>) -> tensor<256x8xf32>
  return %0 : tensor<256x8xf32>
}

// -----

// The bias a linear accumulates onto is copied per tile, inside the loops, from a slice of the
// bias vector. It is never made whole as a 40 x 48 tensor before them: every tile then starts from
// a tensor of its own (which bufferization needs, to write the tile in place).
// CHECK-LABEL: func.func @bias_copied_per_tile
// CHECK-NOT: linalg.broadcast
// CHECK: scf.for
// CHECK: scf.for
// CHECK: linalg.broadcast ins(%{{.*}} : tensor<16xf32>) outs(%{{.*}} : tensor<?x16xf32>)
// CHECK: linalg.matmul
func.func @bias_copied_per_tile(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>, %b: tensor<48xf32>) -> tensor<40x48xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 16, 16, 40>, forge.tile_bytes = array<i64: 1, 2>, relu} : (tensor<40x40xf32>, tensor<40x48xf32>, tensor<48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}
