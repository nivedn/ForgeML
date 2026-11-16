func.func @main(%arg0: tensor<8x10xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  %0 = forge.const dense<0.0> : tensor<4x10xf32>
  %1 = forge.const dense<0.0> : tensor<4xf32>
  %2 = forge.transpose %0 : (tensor<4x10xf32>) -> tensor<10x4xf32>
  %3 = forge.matmul %arg0, %2 : (tensor<8x10xf32>, tensor<10x4xf32>) -> tensor<8x4xf32>
  %4 = forge.add %3, %1 : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  %5 = forge.relu %4 : tensor<8x4xf32>
  return %5, %4 : tensor<8x4xf32>, tensor<8x4xf32>
}
