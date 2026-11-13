// RUN: forge-opt %s --split-input-file --verify-diagnostics

func.func @matmul_inner_dims(%a: tensor<8x10xf32>, %b: tensor<11x4xf32>) {
  // expected-error@+1 {{inner dimensions do not agree: lhs has 10, rhs has 11}}
  %0 = forge.matmul %a, %b : (tensor<8x10xf32>, tensor<11x4xf32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @matmul_result_shape(%a: tensor<8x10xf32>, %b: tensor<10x4xf32>) {
  // expected-error@+1 {{result shape does not match}}
  %0 = forge.matmul %a, %b : (tensor<8x10xf32>, tensor<10x4xf32>) -> tensor<8x5xf32>
  return
}

// -----

func.func @matmul_dtype(%a: tensor<8x10xf32>, %b: tensor<10x4xf64>) {
  // expected-error@+1 {{element types of lhs, rhs and result must match}}
  %0 = forge.matmul %a, %b : (tensor<8x10xf32>, tensor<10x4xf64>) -> tensor<8x4xf32>
  return
}

// -----

func.func @matmul_rhs_rank(%a: tensor<8x10xf32>, %b: tensor<2x10x4xf32>) {
  // expected-error@+1 {{expects lhs of rank >= 2 and rhs of rank 2}}
  %0 = forge.matmul %a, %b : (tensor<8x10xf32>, tensor<2x10x4xf32>) -> tensor<2x8x4xf32>
  return
}

// -----

func.func @transpose_rank(%a: tensor<2x3x4xf32>) {
  // expected-error@+1 {{expects a rank-2 operand, got rank 3}}
  %0 = forge.transpose %a : (tensor<2x3x4xf32>) -> tensor<4x3x2xf32>
  return
}

// -----

func.func @transpose_result_shape(%a: tensor<2x3xf32>) {
  // expected-error@+1 {{result shape must be the operand shape reversed}}
  %0 = forge.transpose %a : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return
}

// -----

func.func @add_not_broadcastable(%a: tensor<8x32xf32>, %b: tensor<31xf32>) {
  // expected-error@+1 {{operands don't have broadcast-compatible shapes}}
  %0 = forge.add %a, %b : (tensor<8x32xf32>, tensor<31xf32>) -> tensor<8x32xf32>
  return
}

// -----

func.func @add_result_shape(%a: tensor<8x32xf32>, %b: tensor<32xf32>) {
  // expected-error@+1 {{not broadcast compatible}}
  %0 = forge.add %a, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x16xf32>
  return
}

// -----

func.func @add_dtype(%a: tensor<8x32xf32>, %b: tensor<32xf64>) {
  // expected-error@+1 {{requires the same element type}}
  %0 = forge.add %a, %b : (tensor<8x32xf32>, tensor<32xf64>) -> tensor<8x32xf32>
  return
}
