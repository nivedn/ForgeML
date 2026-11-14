// RUN: forge-opt %s --forge-print-liveness --mlir-print-op-on-diagnostic=false --verify-diagnostics --split-input-file --allow-unregistered-dialect

// Weights (forge.const) and the argument are external, so only the four ops get a lifetime.
func.func @linear_relu(%x: tensor<8x10xf32>) -> tensor<8x32xf32> {
  %w = forge.const dense<0.0> : tensor<32x10xf32>
  %b = forge.const dense<0.0> : tensor<32xf32>
  // expected-remark@+1 {{live [0, 1], 1280 bytes}}
  %wt = forge.transpose %w : (tensor<32x10xf32>) -> tensor<10x32xf32>
  // expected-remark@+1 {{live [1, 2], 1024 bytes}}
  %mm = forge.matmul %x, %wt : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  // expected-remark@+1 {{live [2, 3], 1024 bytes}}
  %sum = forge.add %mm, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  // expected-remark@+1 {{live [3, 3], 1024 bytes}}
  %r = forge.relu %sum : tensor<8x32xf32>
  return %r : tensor<8x32xf32>
}

// -----

// %a is read again by the add, so it lives past the op that follows it.
func.func @skip_connection(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-remark@+1 {{live [0, 2], 16 bytes}}
  %a = forge.relu %x : tensor<4xf32>
  // expected-remark@+1 {{live [1, 2], 16 bytes}}
  %b = forge.relu %a : tensor<4xf32>
  // expected-remark@+1 {{live [2, 2], 16 bytes}}
  %c = forge.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----

// A returned value lives to the end even when no later op reads it.
func.func @output_lives_to_the_end(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-remark@+1 {{live [0, 1], 16 bytes}}
  %a = forge.relu %x : tensor<4xf32>
  // expected-remark@+1 {{live [1, 1], 16 bytes}}
  %b = forge.relu %x : tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----

// Sizes follow the element type: f32 is 4 bytes, f16 is 2.
func.func @element_size(%x: tensor<3x5xf16>) -> tensor<3x5xf16> {
  // expected-remark@+1 {{live [0, 0], 30 bytes}}
  %a = forge.relu %x : tensor<3x5xf16>
  return %a : tensor<3x5xf16>
}

// -----

func.func @dynamic_shape(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {
  // expected-error@+1 {{needs a static ranked tensor result}}
  %a = forge.relu %x : tensor<?x4xf32>
  return %a : tensor<?x4xf32>
}

// -----

func.func @foreign_op(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{only supports forge ops}}
  %a = "foo.bar"(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----

// expected-error@+1 {{expects a single-block function}}
func.func @two_blocks(%x: tensor<4xf32>) -> tensor<4xf32> {
  "foo.br"()[^bb1] : () -> ()
^bb1:
  return %x : tensor<4xf32>
}
