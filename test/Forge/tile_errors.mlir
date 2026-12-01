// RUN: forge-opt %s --forge-tile=budget=100 --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

// Even the smallest tile (16 x 16 x 16) needs 4096 bytes of staged memory, and the budget is 100.
func.func @budget_too_small(%x: tensor<64x64xf32>, %w: tensor<64x64xf32>) -> tensor<64x64xf32> {
  // expected-error@+1 {{no tile fits: the smallest tile [16, 16, 16] needs 4096 bytes of staged memory (budget 100) and 1024 bytes of accumulator (limit 65536)}}
  %0 = forge.matmul %x, %w : (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
  return %0 : tensor<64x64xf32>
}

// -----

func.func @dynamic_shape(%x: tensor<?x64xf32>, %w: tensor<64x64xf32>) -> tensor<?x64xf32> {
  // expected-error@+1 {{tiling needs static shapes}}
  %0 = forge.matmul %x, %w : (tensor<?x64xf32>, tensor<64x64xf32>) -> tensor<?x64xf32>
  return %0 : tensor<?x64xf32>
}
