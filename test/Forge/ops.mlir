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
