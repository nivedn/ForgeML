// RUN: forge-opt %s | FileCheck %s
// RUN: forge-opt %s | forge-opt | FileCheck %s

// CHECK-LABEL: func.func @linear_relu
func.func @linear_relu(%x: tensor<8x10xf32>) -> tensor<8x32xf32> {
  // CHECK: forge.const dense<0.000000e+00> : tensor<32x10xf32>
  %w = forge.const dense<0.0> : tensor<32x10xf32>
  %b = forge.const dense<0.0> : tensor<32xf32>
  // CHECK: forge.transpose %{{.*}} : (tensor<32x10xf32>) -> tensor<10x32xf32>
  %wt = forge.transpose %w : (tensor<32x10xf32>) -> tensor<10x32xf32>
  // CHECK: forge.matmul %arg0, %{{.*}} : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %mm = forge.matmul %x, %wt : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  // CHECK: forge.add %{{.*}}, %{{.*}} : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %sum = forge.add %mm, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  // CHECK: forge.relu %{{.*}} : tensor<8x32xf32>
  %r = forge.relu %sum : tensor<8x32xf32>
  return %r : tensor<8x32xf32>
}

// A leading batch dimension on the lhs is allowed.
// CHECK-LABEL: func.func @batched_matmul
func.func @batched_matmul(%x: tensor<4x8x10xf32>, %w: tensor<10x32xf32>) -> tensor<4x8x32xf32> {
  // CHECK: forge.matmul
  %0 = forge.matmul %x, %w : (tensor<4x8x10xf32>, tensor<10x32xf32>) -> tensor<4x8x32xf32>
  return %0 : tensor<4x8x32xf32>
}

// The fused form of linear + bias (+ relu): the weight is already [K, N].
// CHECK-LABEL: func.func @fused_linear
func.func @fused_linear(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> (tensor<8x32xf32>, tensor<8x32xf32>) {
  // CHECK: forge.linear %arg0, %arg1, %arg2 : (tensor<8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  // CHECK: forge.linear %arg0, %arg1, %arg2 {relu} : (tensor<8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %1 = forge.linear %x, %w, %b {relu} : (tensor<8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  return %0, %1 : tensor<8x32xf32>, tensor<8x32xf32>
}

// A leading batch dimension on the input is allowed, as for forge.matmul.
// CHECK-LABEL: func.func @batched_linear
func.func @batched_linear(%x: tensor<4x8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<4x8x32xf32> {
  // CHECK: forge.linear
  %0 = forge.linear %x, %w, %b {relu} : (tensor<4x8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<4x8x32xf32>
  return %0 : tensor<4x8x32xf32>
}

// A convolution: NCHW input, OIHW weight, optional bias, strides and padding as attributes.
// CHECK-LABEL: func.func @conv
func.func @conv(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>, %b: tensor<4xf32>) -> (tensor<1x4x8x8xf32>, tensor<1x4x2x2xf32>) {
  // CHECK: forge.conv2d %arg0, %arg1, %arg2 {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<4xf32>) -> tensor<1x4x8x8xf32>
  %0 = forge.conv2d %x, %w, %b {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<4xf32>) -> tensor<1x4x8x8xf32>
  // Without a bias, stride 3 and no padding: (8 - 3) / 3 + 1 = 2 positions along each side.
  // CHECK: forge.conv2d %arg0, %arg1 {padding = array<i64: 0, 0>, strides = array<i64: 3, 3>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x2x2xf32>
  %1 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 3, 3>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x2x2xf32>
  %2 = forge.relu %1 : tensor<1x4x2x2xf32>
  return %0, %2 : tensor<1x4x8x8xf32>, tensor<1x4x2x2xf32>
}

// im2col lays every window out as a row; reshape keeps the elements and changes the shape.
// CHECK-LABEL: func.func @im2col_and_reshape
func.func @im2col_and_reshape(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) -> (tensor<64x27xf32>, tensor<4x27xf32>) {
  // CHECK: forge.im2col %arg0 {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
  // CHECK: forge.reshape %arg1 : (tensor<4x3x3x3xf32>) -> tensor<4x27xf32>
  %1 = forge.reshape %w : (tensor<4x3x3x3xf32>) -> tensor<4x27xf32>
  return %0, %1 : tensor<64x27xf32>, tensor<4x27xf32>
}
