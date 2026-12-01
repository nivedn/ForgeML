// RUN: forge-opt %s --convert-forge-to-linalg --forge-apply-tiling --forge-vectorize --split-input-file | FileCheck %s
// Running it twice changes nothing more: the hints are consumed.
// RUN: forge-opt %s --convert-forge-to-linalg --forge-apply-tiling --forge-vectorize --forge-vectorize --split-input-file | FileCheck %s

// A single tile (8 x 16 x 10 covers the problem, so there is no loop): the matmul is a
// contraction of an 8 x 10 and a 10 x 16 matrix, accumulating onto the 8 x 16 bias; the relu is
// a max on the 8 x 16 vector. Nothing is masked, because every size is known.
// CHECK-LABEL: func.func @one_tile
// CHECK-NOT: forge.vector_sizes
// CHECK-NOT: linalg.matmul
// CHECK-NOT: vector.mask
// CHECK: vector.transfer_read %arg0{{.*}} : tensor<8x10xf32>, vector<8x10xf32>
// CHECK: vector.transfer_read %arg1{{.*}} : tensor<10x16xf32>, vector<10x16xf32>
// CHECK: vector.contract {{.*}} : vector<8x10xf32>, vector<10x16xf32> into vector<8x16xf32>
// CHECK: arith.maximumf %{{.*}}, %{{.*}} : vector<8x16xf32>
// CHECK: vector.transfer_write {{.*}} : vector<8x16xf32>, tensor<8x16xf32>
func.func @one_tile(%x: tensor<8x10xf32>, %w: tensor<10x16xf32>, %b: tensor<16xf32>) -> tensor<8x16xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 8, 16, 16>, forge.tile_bytes = array<i64: 1, 2>, relu} : (tensor<8x10xf32>, tensor<10x16xf32>, tensor<16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

// Tiles that divide the problem (64 x 64 x 48 in 16 x 16 x 16): inside the loops the slices are
// 16 x 16 and so are the vectors. No mask.
// CHECK-LABEL: func.func @even_tiles
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK-NOT: vector.mask
// CHECK: vector.contract {{.*}} : vector<16x16xf32>, vector<16x16xf32> into vector<16x16xf32>
// CHECK: arith.maximumf %{{.*}}, %{{.*}} : vector<16x16xf32>
func.func @even_tiles(%x: tensor<64x64xf32>, %w: tensor<64x48xf32>, %b: tensor<48xf32>) -> tensor<64x48xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 16, 16, 16>, forge.tile_bytes = array<i64: 1, 2>, relu} : (tensor<64x64xf32>, tensor<64x48xf32>, tensor<48xf32>) -> tensor<64x48xf32>
  return %0 : tensor<64x48xf32>
}

// -----

// Tiles that leave a partial last tile (40 = 2 x 16 + 8): the slices have dynamic sizes, the
// vectors still have the size of the full tile, and a mask says how much of each is real.
// CHECK-LABEL: func.func @ragged_tiles
// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: vector.create_mask %{{.*}}, %{{.*}} : vector<16x16xi1>
// CHECK: vector.mask %{{.*}} { vector.contract {{.*}} } : vector<16x16x16xi1> -> vector<16x16xf32>
// CHECK: vector.mask %{{.*}} { vector.transfer_write {{.*}} : vector<16x16xf32>, tensor<?x16xf32> }
// CHECK: arith.maximumf %{{.*}}, %{{.*}} : vector<16x16xf32>
func.func @ragged_tiles(%x: tensor<40x40xf32>, %w: tensor<40x48xf32>, %b: tensor<48xf32>) -> tensor<40x48xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 16, 16, 16>, forge.tile_bytes = array<i64: 1, 2>, relu} : (tensor<40x40xf32>, tensor<40x48xf32>, tensor<48xf32>) -> tensor<40x48xf32>
  return %0 : tensor<40x48xf32>
}

// -----

// Tiles that are not square (8 x 32 x 16): the vector sizes follow the tile, M first, then N.
// CHECK-LABEL: func.func @not_square
// CHECK: vector.contract {{.*}} : vector<8x16xf32>, vector<16x32xf32> into vector<8x32xf32>
// CHECK: arith.maximumf %{{.*}}, %{{.*}} : vector<8x32xf32>
func.func @not_square(%x: tensor<40x48xf32>, %w: tensor<48x64xf32>, %b: tensor<64xf32>) -> tensor<40x64xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 8, 32, 16>, forge.tile_bytes = array<i64: 1, 2>, relu} : (tensor<40x48xf32>, tensor<48x64xf32>, tensor<64xf32>) -> tensor<40x64xf32>
  return %0 : tensor<40x64xf32>
}

// -----

// Without a relu there is only the contraction.
// CHECK-LABEL: func.func @no_relu
// CHECK: vector.contract
// CHECK-NOT: arith.maximumf
func.func @no_relu(%x: tensor<8x10xf32>, %w: tensor<10x16xf32>) -> tensor<8x16xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 8, 16, 16>} : (tensor<8x10xf32>, tensor<10x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

// Only ops that --forge-apply-tiling hinted are vectorized. A matmul with no tile stays a
// linalg op, and so does the im2col gather, which is not a tile.
// CHECK-LABEL: func.func @not_hinted
// CHECK: linalg.matmul ins(%arg0, %arg1 : tensor<8x10xf32>, tensor<10x16xf32>)
// CHECK-NOT: vector.contract
func.func @not_hinted(%x: tensor<8x10xf32>, %w: tensor<10x16xf32>) -> tensor<8x16xf32> {
  %0 = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @im2col_stays_scalar
// CHECK: linalg.generic
// CHECK: tensor.extract %
// CHECK: vector.contract {{.*}} : vector<25x8xf32>, vector<8x8xf32> into vector<25x8xf32>
func.func @im2col_stays_scalar(%x: tensor<1x2x6x6xf32>, %w: tensor<8x2x2x2xf32>) -> tensor<25x8xf32> {
  %cols = forge.im2col %x {kernel = array<i64: 2, 2>, padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x2x6x6xf32>) -> tensor<25x8xf32>
  %flat = forge.reshape %w : (tensor<8x2x2x2xf32>) -> tensor<8x8xf32>
  %wt = forge.transpose %flat : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %0 = forge.matmul %cols, %wt {forge.tile = array<i64: 25, 8, 8>} : (tensor<25x8xf32>, tensor<8x8xf32>) -> tensor<25x8xf32>
  return %0 : tensor<25x8xf32>
}

// -----

// A tile bigger than the problem: 6 x 12 times 10 in a 16 x 16 x 16 tile. The vectors are the
// size of the problem, not of the tile, and nothing is masked.
// CHECK-LABEL: func.func @tile_bigger_than_the_problem
// CHECK-NOT: vector.mask
// CHECK: vector.contract {{.*}} : vector<6x10xf32>, vector<10x12xf32> into vector<6x12xf32>
func.func @tile_bigger_than_the_problem(%x: tensor<6x10xf32>, %w: tensor<10x12xf32>) -> tensor<6x12xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 16, 16, 16>} : (tensor<6x10xf32>, tensor<10x12xf32>) -> tensor<6x12xf32>
  return %0 : tensor<6x12xf32>
}
