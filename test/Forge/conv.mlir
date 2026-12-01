// A convolution network from the importer (Inputs/conv_net.mlir: Conv2d(1, 2, 3, padding=1),
// ReLU, Conv2d(2, 2, 3, stride=2) on a 1x1x8x8 input) through the passes.

// RUN: forge-opt %S/Inputs/conv_net.mlir | forge-opt | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-print-liveness --mlir-print-op-on-diagnostic=false -o /dev/null 2>&1 | FileCheck %s --check-prefix=LIVE
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-fuse | FileCheck %s --check-prefix=FUSE
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-pipeline=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=PIPELINE
// The named pipeline is the four passes one after another.
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-pipeline > %t.pipeline
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-im2col --forge-fuse --forge-tile --forge-memory-plan > %t.explicit
// RUN: diff %t.pipeline %t.explicit

// The text the importer wrote parses, and printing it again keeps every attribute.
// ROUNDTRIP: forge.conv2d %arg0, %{{.*}}, %{{.*}} {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x1x8x8xf32>, tensor<2x1x3x3xf32>, tensor<2xf32>) -> tensor<1x2x8x8xf32>
// ROUNDTRIP: forge.relu {{.*}} : tensor<1x2x8x8xf32>
// ROUNDTRIP: forge.conv2d %{{.*}}, %{{.*}}, %{{.*}} {padding = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x2x8x8xf32>, tensor<2x2x3x3xf32>, tensor<2xf32>) -> tensor<1x2x3x3xf32>

// Three planned values: the first conv (1x2x8x8 f32 = 512 bytes), the relu (512) and the
// second conv (1x2x3x3 = 72). The weights and biases are constants, outside the arena.
// LIVE: live [0, 1], 512 bytes
// LIVE: live [1, 2], 512 bytes
// LIVE: live [2, 2], 72 bytes

// Fusion works on matmul and add, so on their own (without the im2col rewrite) a convolution and
// its relu are left as they are.
// FUSE: forge.conv2d
// FUSE-NEXT: forge.relu
// FUSE-NEXT: forge.conv2d
// FUSE-NOT: forge.linear

// The pipeline rewrites each convolution as im2col and a matmul first, then fuses, tiles and
// plans. No convolution is left; each becomes a forge.linear with a tile. The price is memory:
// the first im2col matrix is 64 x 9 f32 = 2304 bytes, from an input of 256. The arena goes from
// 1024 bytes (the convolutions as they were) to 2888, and the planner still reaches its lower bound.
// PIPELINE: arena 2888 bytes (no reuse 5648, lower bound 2888)
// PIPELINE-NOT: forge.conv2d
// PIPELINE: forge.im2col %arg0 {forge.offset = 0 : i64, forge.size = 2304 : i64
// PIPELINE: forge.linear {{.*}} forge.tile = array<i64: 64, 2, 16>, forge.tile_bytes = array<i64: 8448, 512>
// PIPELINE: forge.im2col {{.*}} forge.size = 648 : i64
// PIPELINE: forge.linear {{.*}} forge.tile = array<i64: 16, 2, 32>, forge.tile_bytes = array<i64: 4608, 128>
