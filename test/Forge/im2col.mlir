// RUN: forge-opt %s --forge-im2col --split-input-file | FileCheck %s
// Running it twice changes nothing more: no convolution is left to rewrite.
// RUN: forge-opt %s --forge-im2col --forge-im2col --split-input-file | FileCheck %s
// RUN: forge-opt %s --forge-im2col --forge-fuse --split-input-file | FileCheck %s --check-prefix=FUSED

// A convolution with a bias and padding. 8 x 8 positions, 3 x 3 x 3 = 27 values each, 4 channels.
// CHECK-LABEL: func.func @padding_and_bias
// CHECK-NOT: forge.conv2d
// CHECK: %[[COLS:.*]] = forge.im2col %arg0 {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
// CHECK-NEXT: %[[FLAT:.*]] = forge.reshape %arg1 : (tensor<4x3x3x3xf32>) -> tensor<4x27xf32>
// CHECK-NEXT: %[[WT:.*]] = forge.transpose %[[FLAT]] : (tensor<4x27xf32>) -> tensor<27x4xf32>
// CHECK-NEXT: %[[MM:.*]] = forge.matmul %[[COLS]], %[[WT]] : (tensor<64x27xf32>, tensor<27x4xf32>) -> tensor<64x4xf32>
// CHECK-NEXT: %[[SUM:.*]] = forge.add %[[MM]], %arg2 : (tensor<64x4xf32>, tensor<4xf32>) -> tensor<64x4xf32>
// CHECK-NEXT: %[[T:.*]] = forge.transpose %[[SUM]] : (tensor<64x4xf32>) -> tensor<4x64xf32>
// CHECK-NEXT: %[[Y:.*]] = forge.reshape %[[T]] : (tensor<4x64xf32>) -> tensor<1x4x8x8xf32>
// CHECK-NEXT: return %[[Y]]
// FUSED-LABEL: func.func @padding_and_bias
// The matmul and the bias add become one linear: this is how a convolution reaches the tiler.
// FUSED: forge.linear %{{.*}}, %{{.*}}, %arg2 : (tensor<64x27xf32>, tensor<27x4xf32>, tensor<4xf32>) -> tensor<64x4xf32>
// FUSED-NOT: forge.matmul
func.func @padding_and_bias(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>, %b: tensor<4xf32>) -> tensor<1x4x8x8xf32> {
  %0 = forge.conv2d %x, %w, %b {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<4xf32>) -> tensor<1x4x8x8xf32>
  return %0 : tensor<1x4x8x8xf32>
}

// -----

// Without a bias there is no add, and the result is the matmul's.
// CHECK-LABEL: func.func @no_bias
// CHECK: forge.im2col %arg0 {kernel = array<i64: 3, 3>, padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<36x27xf32>
// CHECK: forge.matmul %{{.*}}, %{{.*}} : (tensor<36x27xf32>, tensor<27x4xf32>) -> tensor<36x4xf32>
// CHECK-NOT: forge.add
// CHECK: forge.transpose %{{.*}} : (tensor<36x4xf32>) -> tensor<4x36xf32>
// CHECK-NEXT: forge.reshape %{{.*}} : (tensor<4x36xf32>) -> tensor<1x4x6x6xf32>
// FUSED-LABEL: func.func @no_bias
// FUSED-NOT: forge.linear
func.func @no_bias(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) -> tensor<1x4x6x6xf32> {
  %0 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x6x6xf32>
  return %0 : tensor<1x4x6x6xf32>
}

// -----

// A rectangular kernel and different strides and padding on each axis: the attributes are copied,
// and the kernel comes from the weight. 9 wide input, 3 x 2 kernel, 5 x 6 positions.
// CHECK-LABEL: func.func @rectangular
// CHECK: forge.im2col %arg0 {kernel = array<i64: 3, 2>, padding = array<i64: 1, 0>, strides = array<i64: 2, 1>} : (tensor<1x2x9x7xf32>) -> tensor<30x12xf32>
// CHECK: forge.reshape %arg1 : (tensor<5x2x3x2xf32>) -> tensor<5x12xf32>
// CHECK: forge.reshape %{{.*}} : (tensor<5x30xf32>) -> tensor<1x5x5x6xf32>
// FUSED-LABEL: func.func @rectangular
func.func @rectangular(%x: tensor<1x2x9x7xf32>, %w: tensor<5x2x3x2xf32>, %b: tensor<5xf32>) -> tensor<1x5x5x6xf32> {
  %0 = forge.conv2d %x, %w, %b {padding = array<i64: 1, 0>, strides = array<i64: 2, 1>} : (tensor<1x2x9x7xf32>, tensor<5x2x3x2xf32>, tensor<5xf32>) -> tensor<1x5x5x6xf32>
  return %0 : tensor<1x5x5x6xf32>
}

// -----

// A 1 x 1 kernel is a matmul over the channels, with one row per pixel.
// CHECK-LABEL: func.func @pointwise
// CHECK: forge.im2col %arg0 {kernel = array<i64: 1, 1>, padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x6x6xf32>) -> tensor<36x4xf32>
// CHECK: forge.matmul %{{.*}}, %{{.*}} : (tensor<36x4xf32>, tensor<4x3xf32>) -> tensor<36x3xf32>
func.func @pointwise(%x: tensor<1x4x6x6xf32>, %w: tensor<3x4x1x1xf32>) -> tensor<1x3x6x6xf32> {
  %0 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x4x6x6xf32>, tensor<3x4x1x1xf32>) -> tensor<1x3x6x6xf32>
  return %0 : tensor<1x3x6x6xf32>
}

// -----

// A batch of two is left alone: putting the output back into NCHW would need a permute of a
// 3-D tensor, which the dialect does not have yet.
// CHECK-LABEL: func.func @batch_of_two
// CHECK: forge.conv2d
// CHECK-NOT: forge.im2col
func.func @batch_of_two(%x: tensor<2x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) -> tensor<2x4x8x8xf32> {
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<2x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<2x4x8x8xf32>
  return %0 : tensor<2x4x8x8xf32>
}

// -----

// Everything else in the function is untouched, and the relu reads the rewritten result.
// CHECK-LABEL: func.func @conv_then_relu
// CHECK: %[[Y:.*]] = forge.reshape %{{.*}} : (tensor<4x64xf32>) -> tensor<1x4x8x8xf32>
// CHECK-NEXT: forge.relu %[[Y]] : tensor<1x4x8x8xf32>
func.func @conv_then_relu(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32> {
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  %1 = forge.relu %0 : tensor<1x4x8x8xf32>
  return %1 : tensor<1x4x8x8xf32>
}

// -----

// Two convolutions in a row are both rewritten.
// CHECK-LABEL: func.func @two_convs
// CHECK-NOT: forge.conv2d
// CHECK: forge.im2col %arg0
// CHECK: forge.im2col %{{.*}} {kernel = array<i64: 3, 3>, padding = array<i64: 0, 0>, strides = array<i64: 2, 2>}
func.func @two_convs(%x: tensor<1x1x8x8xf32>, %w1: tensor<2x1x3x3xf32>, %w2: tensor<2x2x3x3xf32>) -> tensor<1x2x3x3xf32> {
  %0 = forge.conv2d %x, %w1 {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x1x8x8xf32>, tensor<2x1x3x3xf32>) -> tensor<1x2x8x8xf32>
  %1 = forge.conv2d %0, %w2 {padding = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x2x8x8xf32>, tensor<2x2x3x3xf32>) -> tensor<1x2x3x3xf32>
  return %1 : tensor<1x2x3x3xf32>
}
