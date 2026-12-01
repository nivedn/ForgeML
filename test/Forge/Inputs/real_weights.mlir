func.func @main(%arg0: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %0 = forge.const dense_resource<p_0_weight> : tensor<4x5xf32>
  %1 = forge.const dense<0.0> : tensor<4xf32>
  %2 = forge.const dense_resource<p_2_weight> : tensor<5x4xf32>
  %3 = forge.const dense<[-0.3125, -0.1875, -0.0625, 0.0625, 0.1875]> : tensor<5xf32>
  %4 = forge.transpose %0 : (tensor<4x5xf32>) -> tensor<5x4xf32>
  %5 = forge.matmul %arg0, %4 : (tensor<3x5xf32>, tensor<5x4xf32>) -> tensor<3x4xf32>
  %6 = forge.add %5, %1 : (tensor<3x4xf32>, tensor<4xf32>) -> tensor<3x4xf32>
  %7 = forge.relu %6 : tensor<3x4xf32>
  %8 = forge.transpose %2 : (tensor<5x4xf32>) -> tensor<4x5xf32>
  %9 = forge.matmul %7, %8 : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
  %10 = forge.add %9, %3 : (tensor<3x5xf32>, tensor<5xf32>) -> tensor<3x5xf32>
  return %10 : tensor<3x5xf32>
}

{-#
  dialect_resources: {
    builtin: {
      p_0_weight: "0x040000000000a0bf000090bf000080bf000060bf000040bf000020bf000000bf0000c0be000080be000000be000000000000003e0000803e0000c03e0000003f0000203f0000403f0000603f0000803f0000903f",
      p_2_weight: "0x040000000000a0bf000090bf000080bf000060bf000040bf000020bf000000bf0000c0be000080be000000be000000000000003e0000803e0000c03e0000003f0000203f0000403f0000603f0000803f0000903f"
    }
  }
#-}
