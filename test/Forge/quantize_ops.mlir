// RUN: forge-opt %s --split-input-file | forge-opt | FileCheck %s

// The three int8 ops (T80): quantize and dequantize with one scale or one per channel, and the
// integer matmul that accumulates in i32.

// CHECK-LABEL: func.func @round_trip
// CHECK: forge.quantize %arg0 {scale = [5.000000e-02 : f32]} : (tensor<4x8xf32>) -> tensor<4x8xi8>
// CHECK: forge.qmatmul %{{.*}}, %arg1 : (tensor<4x8xi8>, tensor<8x3xi8>) -> tensor<4x3xi32>
// CHECK: forge.dequantize %{{.*}} {axis = 1 : i64, scale = [1.000000e-01 : f32, 2.000000e-01 : f32, 3.000000e-01 : f32]} : (tensor<4x3xi32>) -> tensor<4x3xf32>
func.func @round_trip(%x: tensor<4x8xf32>, %w: tensor<8x3xi8>) -> tensor<4x3xf32> {
  %q = forge.quantize %x {scale = [0.05 : f32]} : (tensor<4x8xf32>) -> tensor<4x8xi8>
  %acc = forge.qmatmul %q, %w : (tensor<4x8xi8>, tensor<8x3xi8>) -> tensor<4x3xi32>
  %y = forge.dequantize %acc {scale = [0.1 : f32, 0.2 : f32, 0.3 : f32], axis = 1 : i64} : (tensor<4x3xi32>) -> tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

// -----

// CHECK-LABEL: func.func @per_channel_quantize
// CHECK: forge.quantize %arg0 {axis = 0 : i64, scale = [1.000000e+00 : f32, 2.000000e+00 : f32]}
func.func @per_channel_quantize(%x: tensor<2x5xf32>) -> tensor<2x5xi8> {
  %q = forge.quantize %x {scale = [1.0 : f32, 2.0 : f32], axis = 0 : i64} : (tensor<2x5xf32>) -> tensor<2x5xi8>
  return %q : tensor<2x5xi8>
}

// -----

// CHECK-LABEL: func.func @dequantize_an_i8
// CHECK: forge.dequantize %arg0 {scale = [2.500000e-01 : f32]} : (tensor<3xi8>) -> tensor<3xf32>
func.func @dequantize_an_i8(%q: tensor<3xi8>) -> tensor<3xf32> {
  %x = forge.dequantize %q {scale = [0.25 : f32]} : (tensor<3xi8>) -> tensor<3xf32>
  return %x : tensor<3xf32>
}
