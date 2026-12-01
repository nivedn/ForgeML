// RUN: forge-opt %S/../Forge/Inputs/conv_net.mlir --forge-npu-pipeline --mlir-print-op-on-diagnostic=false 2>/dev/null | FileCheck %s

// Two convolutions (a 3 x 3 with padding 1, a strided 3 x 3) on one 8 x 8 image: the host builds
// the first im2col matrix from the image, the NPU multiplies it with the folded weight and
// stores [pixels, channels]; the host builds the second from those pixels; the last result is
// laid out as NCHW. The ReLU between them is on the first matmul.

// CHECK-LABEL: func.func @main(%arg0: memref<8x8xf32>, %arg1: memref<6x3xf32>)
// CHECK: npu.host.im2col %arg0 to %[[COLS1:.*]] {image = array<i64: 1, 8, 8>, kernel = array<i64: 3, 3>, layout = "nchw", npu.origin = "forge.conv2d#0"
// CHECK: npu.dma.load %[[COLS1]]
// CHECK: npu.eltwise bias_add
// CHECK: npu.eltwise relu
// CHECK: npu.dma.store %{{.*}} to %[[PIXELS:.*]][
// CHECK: npu.host.im2col %[[PIXELS]] to %[[COLS2:.*]] {image = array<i64: 2, 8, 8>, kernel = array<i64: 3, 3>, layout = "pixels", npu.origin = "forge.conv2d#1", padding = array<i64: 0, 0>, strides = array<i64: 2, 2>}
// CHECK: npu.dma.load %[[COLS2]]
// CHECK: npu.dma.store %{{.*}} to %[[OUT:.*]][
// CHECK: npu.host.to_nchw %[[OUT]] to %arg1 {image = array<i64: 2, 3, 3>, npu.origin = "host.to_nchw"}
// CHECK-NOT: forge.conv2d
