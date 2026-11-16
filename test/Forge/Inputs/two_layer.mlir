func.func @main(%arg0: tensor<8x10xf32>) -> tensor<8x4xf32> {
  %0 = forge.const dense<0.0> : tensor<16x10xf32>
  %1 = forge.const dense<0.0> : tensor<16xf32>
  %2 = forge.const dense<0.0> : tensor<4x16xf32>
  %3 = forge.const dense<0.0> : tensor<4xf32>
  %4 = forge.transpose %0 : (tensor<16x10xf32>) -> tensor<10x16xf32>
  %5 = forge.matmul %arg0, %4 : (tensor<8x10xf32>, tensor<10x16xf32>) -> tensor<8x16xf32>
  %6 = forge.add %5, %1 : (tensor<8x16xf32>, tensor<16xf32>) -> tensor<8x16xf32>
  %7 = forge.relu %6 : tensor<8x16xf32>
  %8 = forge.transpose %2 : (tensor<4x16xf32>) -> tensor<16x4xf32>
  %9 = forge.matmul %7, %8 : (tensor<8x16xf32>, tensor<16x4xf32>) -> tensor<8x4xf32>
  %10 = forge.add %9, %3 : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  return %10 : tensor<8x4xf32>
}
