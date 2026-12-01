func.func @main(%arg0: tensor<1x1x8x8xf32>) -> tensor<1x2x3x3xf32> {
  %0 = forge.const dense_resource<p_0_weight> : tensor<2x1x3x3xf32>
  %1 = forge.const dense<[-0.125, 0.0]> : tensor<2xf32>
  %2 = forge.const dense_resource<p_2_weight> : tensor<2x2x3x3xf32>
  %3 = forge.const dense<[-0.125, 0.0]> : tensor<2xf32>
  %4 = forge.conv2d %arg0, %0, %1 {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x1x8x8xf32>, tensor<2x1x3x3xf32>, tensor<2xf32>) -> tensor<1x2x8x8xf32>
  %5 = forge.relu %4 : tensor<1x2x8x8xf32>
  %6 = forge.conv2d %5, %2, %3 {padding = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x2x8x8xf32>, tensor<2x2x3x3xf32>, tensor<2xf32>) -> tensor<1x2x3x3xf32>
  return %6 : tensor<1x2x3x3xf32>
}

{-#
  dialect_resources: {
    builtin: {
      p_0_weight: "0x04000000000090bf000080bf000060bf000040bf000020bf000000bf0000c0be000080be000000be000000000000003e0000803e0000c03e0000003f0000203f0000403f0000603f0000803f",
      p_2_weight: "0x04000000000010c0000008c0000000c00000f0bf0000e0bf0000d0bf0000c0bf0000b0bf0000a0bf000090bf000080bf000060bf000040bf000020bf000000bf0000c0be000080be000000be000000000000003e0000803e0000c03e0000003f0000203f0000403f0000603f0000803f0000903f0000a03f0000b03f0000c03f0000d03f0000e03f0000f03f0000004000000840"
    }
  }
#-}
