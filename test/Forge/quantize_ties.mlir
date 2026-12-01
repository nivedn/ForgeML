// RUN: forge-opt %s --forge-quantize="act-scales=1.0" | FileCheck %s

// The weights are rounded half to even: with a channel peak of 127 the scale is exactly 1 and the
// values 62.5, 0.5 and -62.5 are ties. Half to even gives 62, 0 and -62 (half up would give 63, 1
// and -62).

// CHECK-LABEL: func.func @ties
// CHECK: forge.const dense<{{\[}}[127], [62], [0], [-62]]> : tensor<4x1xi8>
func.func @ties(%x: tensor<2x4xf32>) -> tensor<2x1xf32> {
  %w = forge.const dense<[[127.0], [62.5], [0.5], [-62.5]]> : tensor<4x1xf32>
  %y = forge.matmul %x, %w : (tensor<2x4xf32>, tensor<4x1xf32>) -> tensor<2x1xf32>
  return %y : tensor<2x1xf32>
}
