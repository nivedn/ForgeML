// RUN: forge-opt %s --convert-forge-to-npu --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

func.func @no_tile(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // expected-error@+1 {{no tile: run --forge-tile first (with min-tile=32 for the NPU)}}
  %0 = forge.matmul %x, %y : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

func.func @unfused_add(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = forge.matmul %x, %y {forge.tile = array<i64: 16, 16, 16>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  // expected-error@+1 {{forge.add is not supported on the NPU by itself: run --forge-fuse so it joins a matmul}}
  %1 = forge.add %0, %x : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

func.func @transpose_of_a_run_time_value(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %t = forge.transpose %x : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // expected-error@+1 {{the rhs is the transpose of a value known only at run time; the NPU has no transposing DMA, so only transposes of constants are supported}}
  %0 = forge.matmul %x, %t {forge.tile = array<i64: 16, 16, 16>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

func.func @rank_three(%x: tensor<2x8x8xf32>, %y: tensor<8x8xf32>) -> tensor<2x8x8xf32> {
  // expected-error@+1 {{the lhs must have rank 2 on the NPU}}
  %0 = forge.matmul %x, %y {forge.tile = array<i64: 16, 16, 16>} : (tensor<2x8x8xf32>, tensor<8x8xf32>) -> tensor<2x8x8xf32>
  return %0 : tensor<2x8x8xf32>
}

// -----

func.func @returns_an_argument(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // expected-error@+1 {{a returned value must be the result of a matmul, a linear or a convolution}}
  return %x : tensor<8x8xf32>
}

// -----

func.func @same_value_twice(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = forge.matmul %x, %y {forge.tile = array<i64: 16, 16, 16>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  // expected-error@+1 {{the same value is returned twice}}
  return %0, %0 : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

func.func @runtime_bias(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>, %b: tensor<8xf32>) -> tensor<8x8xf32> {
  // expected-error@+1 {{the bias must be a constant: it is DMA-ed as a row of DDR}}
  %0 = forge.linear %x, %y, %b {forge.tile = array<i64: 16, 16, 16>} : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

func.func @tile_of_zero(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // expected-error@+1 {{tile sizes must be positive}}
  %0 = forge.matmul %x, %y {forge.tile = array<i64: 0, 16, 16>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

func.func @a_function_that_is_not_forge_is_left_alone() {
  return
}
