// A convolution network from the importer (Inputs/conv_net.mlir: Conv2d(1, 2, 3, padding=1),
// ReLU, Conv2d(2, 2, 3, stride=2) on a 1x1x8x8 input) through the passes.

// RUN: forge-opt %S/Inputs/conv_net.mlir | forge-opt | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-print-liveness --mlir-print-op-on-diagnostic=false -o /dev/null 2>&1 | FileCheck %s --check-prefix=LIVE
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-fuse | FileCheck %s --check-prefix=FUSE
// RUN: forge-opt %S/Inputs/conv_net.mlir --forge-pipeline=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=PIPELINE

// The text the importer wrote parses, and printing it again keeps every attribute.
// ROUNDTRIP: forge.conv2d %arg0, %{{.*}}, %{{.*}} {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x1x8x8xf32>, tensor<2x1x3x3xf32>, tensor<2xf32>) -> tensor<1x2x8x8xf32>
// ROUNDTRIP: forge.relu {{.*}} : tensor<1x2x8x8xf32>
// ROUNDTRIP: forge.conv2d %{{.*}}, %{{.*}}, %{{.*}} {padding = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x2x8x8xf32>, tensor<2x2x3x3xf32>, tensor<2xf32>) -> tensor<1x2x3x3xf32>

// Three planned values: the first conv (1x2x8x8 f32 = 512 bytes), the relu (512) and the
// second conv (1x2x3x3 = 72). The weights and biases are constants, outside the arena.
// LIVE: live [0, 1], 512 bytes
// LIVE: live [1, 2], 512 bytes
// LIVE: live [2, 2], 72 bytes

// Fusion works on matmul and add, so a convolution and its relu are left as they are.
// FUSE: forge.conv2d
// FUSE-NEXT: forge.relu
// FUSE-NEXT: forge.conv2d
// FUSE-NOT: forge.linear

// The planner reaches its lower bound: the first conv and the relu are alive together (1024
// bytes) and the second conv fits in the first conv's old space. Convolutions are not tiled yet.
// PIPELINE: arena 1024 bytes (no reuse 1096, lower bound 1024)
// PIPELINE: forge.conv2d %arg0, {{.*}} {forge.offset = 0 : i64, forge.size = 512 : i64, padding = array<i64: 1, 1>
// PIPELINE: forge.relu {{.*}} {forge.offset = 512 : i64, forge.size = 512 : i64}
// PIPELINE: forge.conv2d {{.*}} {forge.offset = 0 : i64, forge.size = 72 : i64, padding = array<i64: 0, 0>
// PIPELINE-NOT: forge.tile
