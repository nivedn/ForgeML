func.func @main(%arg0: tensor<8x10xf32>) -> (tensor<8x10xf32>, tensor<8x10xf32>) {
  %0 = forge.relu %arg0 : tensor<8x10xf32>
  return %0, %0 : tensor<8x10xf32>, tensor<8x10xf32>
}
