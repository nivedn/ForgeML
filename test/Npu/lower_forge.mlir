// RUN: forge-opt %s --convert-forge-to-npu | FileCheck %s
// RUN: forge-opt %s --convert-forge-to-npu --npu-plan-sram --npu-verify-sram -o /dev/null
// RUN: forge-opt %s --forge-npu-pipeline --mlir-print-op-on-diagnostic=false -o /dev/null
// RUN: forge-opt %S/../Forge/Inputs/two_layer.mlir --forge-npu-pipeline --mlir-print-op-on-diagnostic=false -o /dev/null
// RUN: forge-opt %S/../Forge/Inputs/real_weights.mlir --forge-npu-pipeline --mlir-print-op-on-diagnostic=false -o /dev/null

// One output tile, one K step: the whole layer is a single tile of 4 x 2 x 3.
// The constant weight [2, 3] is transposed here, at compile time, into a [3, 2] global; the
// bias becomes a row; the result is written to an extra argument.

// CHECK-DAG: memref.global "private" constant @forge_const_0 : memref<3x2xf32> = dense<{{\[\[}}1.000000e+00, 4.000000e+00], [2.000000e+00, 5.000000e+00], [3.000000e+00, 6.000000e+00]]>
// CHECK-DAG: memref.global "private" constant @forge_const_1 : memref<1x2xf32> = dense<[
// CHECK-LABEL: func.func @one_tile(%arg0: memref<4x3xf32>, %arg1: memref<4x2xf32>)
// CHECK-NOT: forge.
// CHECK: %[[W:.*]] = memref.get_global @forge_const_0 : memref<3x2xf32>
// CHECK: %[[B:.*]] = memref.get_global @forge_const_1 : memref<1x2xf32>
// CHECK: %[[C:.*]] = npu.sram.alloc : memref<4x2xf32, 1>
// CHECK: %[[A:.*]] = npu.sram.alloc : memref<4x3xf32, 1>
// CHECK: %[[WS:.*]] = npu.sram.alloc : memref<3x2xf32, 1>
// CHECK: npu.dma.load %arg0[%{{.*}}, %{{.*}}] to %[[A]]
// CHECK: npu.dma.load %[[W]][%{{.*}}, %{{.*}}] to %[[WS]]
// CHECK: npu.matmul_tile %[[A]], %[[WS]], %[[C]] {npu.origin = "forge.linear#0"} :
// CHECK-NOT: accumulate
// CHECK: %[[BS:.*]] = npu.sram.alloc : memref<1x2xf32, 1>
// CHECK: npu.dma.load %[[B]][%{{.*}}, %{{.*}}] to %[[BS]]
// CHECK: npu.eltwise bias_add %[[C]], %[[BS]]
// CHECK: npu.eltwise relu %[[C]]
// CHECK: npu.dma.store %[[C]] to %arg1[%{{.*}}, %{{.*}}]
// CHECK: return
func.func @one_tile(%x: tensor<4x3xf32>) -> tensor<4x2xf32> {
  %w = forge.const dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %b = forge.const dense<[0.5, -0.5]> : tensor<2xf32>
  %wt = forge.transpose %w : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %y = forge.linear %x, %wt, %b {relu, forge.tile = array<i64: 16, 16, 16>} : (tensor<4x3xf32>, tensor<3x2xf32>, tensor<2xf32>) -> tensor<4x2xf32>
  return %y : tensor<4x2xf32>
}

// Tiles of 16 over a 20 x 18 output with K = 24: the edge tiles are smaller (4 rows, 2 columns,
// 8 of K). Four output tiles, two K steps each; the second K step accumulates.

// CHECK-LABEL: func.func @edges
// CHECK-COUNT-8: npu.matmul_tile
// CHECK-NOT: npu.matmul_tile
func.func @edges(%x: tensor<20x24xf32>, %y: tensor<24x18xf32>) -> tensor<20x18xf32> {
  %0 = forge.matmul %x, %y {forge.tile = array<i64: 16, 16, 16>} : (tensor<20x24xf32>, tensor<24x18xf32>) -> tensor<20x18xf32>
  return %0 : tensor<20x18xf32>
}

// The shapes of the buffers of the corner tile: 4 x 2 output, K steps of 16 and 8.
// CHECK-LABEL: func.func @edges_shapes
// CHECK: npu.sram.alloc : memref<4x2xf32, 1>
// CHECK: npu.sram.alloc : memref<4x16xf32, 1>
// CHECK: npu.sram.alloc : memref<16x2xf32, 1>
// CHECK: npu.sram.alloc : memref<4x8xf32, 1>
// CHECK: npu.sram.alloc : memref<8x2xf32, 1>
func.func @edges_shapes(%x: tensor<4x24xf32>, %y: tensor<24x2xf32>) -> tensor<4x2xf32> {
  %0 = forge.matmul %x, %y {forge.tile = array<i64: 16, 16, 16>} : (tensor<4x24xf32>, tensor<24x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// An intermediate result is a DDR buffer, not an argument; the returned one is the argument.

// CHECK-LABEL: func.func @two_layers
// CHECK: %[[MID:.*]] = memref.alloc() : memref<4x5xf32>
// CHECK: npu.dma.store %{{.*}} to %[[MID]]{{.*}}"forge.matmul#0"
// CHECK: npu.dma.load %[[MID]]{{.*}}"forge.matmul#1"
// CHECK: npu.dma.store %{{.*}} to %arg2{{.*}}"forge.matmul#1"
func.func @two_layers(%x: tensor<4x3xf32>, %w: tensor<3x5xf32>) -> tensor<4x2xf32> {
  %w2 = forge.const dense<1.0> : tensor<5x2xf32>
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 16, 16, 16>} : (tensor<4x3xf32>, tensor<3x5xf32>) -> tensor<4x5xf32>
  %1 = forge.matmul %0, %w2 {forge.tile = array<i64: 16, 16, 16>} : (tensor<4x5xf32>, tensor<5x2xf32>) -> tensor<4x2xf32>
  return %1 : tensor<4x2xf32>
}

// A constant that is all one value is transposed without being read: it stays one value, with the
// new shape (the importer's placeholder weights are like this: two_layer.mlir above).

// CHECK-LABEL: func.func @splat_weight
// CHECK: memref.get_global @forge_const_{{[0-9]+}} : memref<7x3xf32>
func.func @splat_weight(%x: tensor<2x7xf32>) -> tensor<2x3xf32> {
  %w = forge.const dense<0.25> : tensor<3x7xf32>
  %wt = forge.transpose %w : (tensor<3x7xf32>) -> tensor<7x3xf32>
  %0 = forge.matmul %x, %wt {forge.tile = array<i64: 16, 16, 16>} : (tensor<2x7xf32>, tensor<7x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}
