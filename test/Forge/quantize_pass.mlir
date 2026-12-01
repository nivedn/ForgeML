// RUN: forge-opt %s --forge-quantize="act-scales=0.5,0.25" | FileCheck %s
// RUN: forge-opt %s --forge-quantize="act-scales=0.5,0.25" --forge-quantize="act-scales=" | FileCheck %s
// RUN: forge-opt %s --forge-quantize="act-scales=0.5,0.25" --convert-forge-to-linalg | FileCheck %s --check-prefix=LOWER

// A linear and a matmul with constant weights. Each becomes quantize, qmatmul, dequantize with
// the activation scale times the per-channel weight scale; the bias and the relu follow in float,
// and the float weights are gone. The weight [[2, -1], [1, 4]] has channel peaks 2 and 4, so
// weight scales 2/127 and 4/127 and the int8 weights [[127, -32], [64, 127]]
// (round(-1 / (4/127)) = -32 and round(1 / (2/127)) = 63.5 -> 64, half to even).

// CHECK-LABEL: func.func @linear_and_matmul
// CHECK-NOT: forge.linear
// CHECK-NOT: forge.matmul
// CHECK: %[[BIAS:.*]] = forge.const dense<[1.000000e+00, -1.000000e+00]> : tensor<2xf32>
// CHECK: %[[XQ:.*]] = forge.quantize %arg0 {scale = [5.000000e-01 : f32]} : (tensor<3x2xf32>) -> tensor<3x2xi8>
// CHECK: %[[WQ:.*]] = forge.const dense<[{{\[}}127, -32], [64, 127]]> : tensor<2x2xi8>
// CHECK: %[[ACC:.*]] = forge.qmatmul %[[XQ]], %[[WQ]] : (tensor<3x2xi8>, tensor<2x2xi8>) -> tensor<3x2xi32>
// CHECK: %[[Y:.*]] = forge.dequantize %[[ACC]] {axis = 1 : i64, scale = [
// CHECK-SAME: : (tensor<3x2xi32>) -> tensor<3x2xf32>
// CHECK: %[[SUM:.*]] = forge.add %[[Y]], %[[BIAS]]
// CHECK: %[[R:.*]] = forge.relu %[[SUM]]
// CHECK: %[[X2:.*]] = forge.quantize %[[R]] {scale = [2.500000e-01 : f32]}
// CHECK: forge.qmatmul %[[X2]]
// CHECK-NOT: forge.const dense<{{.*}}f32>
// LOWER-LABEL: func.func @linear_and_matmul
// LOWER-NOT: forge.
// LOWER: arith.divf
// LOWER: arith.fptosi
// LOWER: linalg.matmul ins({{.*}}tensor<3x2xi8>, tensor<2x2xi8>) outs({{.*}}tensor<3x2xi32>)
// LOWER: arith.sitofp
func.func @linear_and_matmul(%x: tensor<3x2xf32>) -> tensor<3x2xf32> {
  %w = forge.const dense<[[2.0, 1.0], [-1.0, 4.0]]> : tensor<2x2xf32>
  %wt = forge.transpose %w : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %b = forge.const dense<[1.0, -1.0]> : tensor<2xf32>
  %h = forge.linear %x, %wt, %b {relu} : (tensor<3x2xf32>, tensor<2x2xf32>, tensor<2xf32>) -> tensor<3x2xf32>
  %w2 = forge.const dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf32>
  %y = forge.matmul %h, %w2 : (tensor<3x2xf32>, tensor<2x2xf32>) -> tensor<3x2xf32>
  return %y : tensor<3x2xf32>
}
