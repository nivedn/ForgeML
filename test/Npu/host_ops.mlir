// RUN: forge-opt %s | forge-opt | FileCheck %s

// The two ops that run on the host (docs/npu-design.md, "T79"): the im2col matrix of one image is
// built in DDR and the result of a convolution is laid out as NCHW. 8 x 8 positions, 3 x 3
// kernel, padding 1, one channel: 64 rows of 9; then the pixels of 2 output channels.

// CHECK-LABEL: func.func @both
// CHECK: npu.host.im2col %arg0 to %arg1 {image = array<i64: 1, 8, 8>, kernel = array<i64: 3, 3>, layout = "nchw", padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : memref<8x8xf32> to memref<64x9xf32>
// CHECK: npu.host.to_nchw %arg2 to %arg3 {image = array<i64: 2, 8, 8>} : memref<64x2xf32> to memref<16x8xf32>
func.func @both(%x: memref<8x8xf32>, %cols: memref<64x9xf32>, %pix: memref<64x2xf32>, %out: memref<16x8xf32>) {
  npu.host.im2col %x to %cols {image = array<i64: 1, 8, 8>, kernel = array<i64: 3, 3>, layout = "nchw", padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : memref<8x8xf32> to memref<64x9xf32>
  npu.host.to_nchw %pix to %out {image = array<i64: 2, 8, 8>} : memref<64x2xf32> to memref<16x8xf32>
  return
}
