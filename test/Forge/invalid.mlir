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


// -----

func.func @linear_inner_dims(%x: tensor<8x10xf32>, %w: tensor<11x4xf32>, %b: tensor<4xf32>) {
  // expected-error@+1 {{inner dimensions do not agree: input has 10, weight has 11}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<11x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @linear_bias_length(%x: tensor<8x10xf32>, %w: tensor<10x4xf32>, %b: tensor<5xf32>) {
  // expected-error@+1 {{bias length does not match the weight's output size: bias has 5, weight has 4}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x4xf32>, tensor<5xf32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @linear_bias_rank(%x: tensor<8x10xf32>, %w: tensor<10x4xf32>, %b: tensor<8x4xf32>) {
  // expected-error@+1 {{expects a rank-1 bias, got rank 2}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x4xf32>, tensor<8x4xf32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @linear_result_shape(%x: tensor<8x10xf32>, %w: tensor<10x4xf32>, %b: tensor<4xf32>) {
  // expected-error@+1 {{result shape does not match input[..., M, K] x weight[K, N]}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x4xf32>, tensor<4xf32>) -> tensor<8x5xf32>
  return
}

// -----

func.func @linear_dtype_bias(%x: tensor<8x10xf32>, %w: tensor<10x4xf32>, %b: tensor<4xf64>) {
  // expected-error@+1 {{element types of input, weight, bias and result must match}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x4xf32>, tensor<4xf64>) -> tensor<8x4xf32>
  return
}

// -----

func.func @linear_dtype_weight(%x: tensor<8x10xf32>, %w: tensor<10x4xf64>, %b: tensor<4xf32>) {
  // expected-error@+1 {{element types of input, weight, bias and result must match}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x4xf64>, tensor<4xf32>) -> tensor<8x4xf32>
  return
}

// -----

func.func @linear_dtype_result(%x: tensor<8x10xf32>, %w: tensor<10x4xf32>, %b: tensor<4xf32>) {
  // expected-error@+1 {{element types of input, weight, bias and result must match}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<10x4xf32>, tensor<4xf32>) -> tensor<8x4xf64>
  return
}

// -----

func.func @linear_weight_rank(%x: tensor<8x10xf32>, %w: tensor<2x10x4xf32>, %b: tensor<4xf32>) {
  // expected-error@+1 {{expects input of rank >= 2 and weight of rank 2}}
  %0 = forge.linear %x, %w, %b : (tensor<8x10xf32>, tensor<2x10x4xf32>, tensor<4xf32>) -> tensor<2x8x4xf32>
  return
}

// -----

func.func @conv_channels(%x: tensor<1x3x8x8xf32>, %w: tensor<4x2x3x3xf32>) {
  // expected-error@+1 {{channel counts do not agree: input has 3, weight has 2}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x2x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_result_shape(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{result shape does not match the convolution of the input: expected 1x4x6x6}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_stride_rounds_down(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{expected 1x4x3x3}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x4x4xf32>
  return
}

// -----

func.func @conv_kernel_too_big(%x: tensor<1x3x2x2xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{the kernel does not fit the padded input: 3 > 2}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x2x2xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x1x1xf32>
  return
}

// -----

func.func @conv_bias_length(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>, %b: tensor<5xf32>) {
  // expected-error@+1 {{expects a bias vector with one element per output channel (4)}}
  %0 = forge.conv2d %x, %w, %b {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<5xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_bias_rank(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>, %b: tensor<4x1xf32>) {
  // expected-error@+1 {{expects a bias vector with one element per output channel (4)}}
  %0 = forge.conv2d %x, %w, %b {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<4x1xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_rank(%x: tensor<3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{expects a rank-4 input (NCHW) and weight (OIHW)}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_dtype(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf64>) {
  // expected-error@+1 {{element types of input, weight and result must match}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf64>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_bias_dtype(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>, %b: tensor<4xf64>) {
  // expected-error@+1 {{element types of input, weight and result must match}}
  %0 = forge.conv2d %x, %w, %b {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<4xf64>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_strides_zero(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{strides must be at least 1}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 0, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_negative_padding(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{padding must not be negative}}
  %0 = forge.conv2d %x, %w {padding = array<i64: -1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_three_strides(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{strides and padding must have two elements each}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf32>
  return
}

// -----

func.func @conv_dynamic(%x: tensor<?x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{expects static shapes}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<?x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<?x4x8x8xf32>
  return
}

// -----

func.func @conv_result_dtype(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) {
  // expected-error@+1 {{element types of input, weight and result must match}}
  %0 = forge.conv2d %x, %w {padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x8x8xf64>
  return
}

// -----

func.func @reshape_count(%x: tensor<4x3xf32>) {
  // expected-error@+1 {{element counts differ: operand has 12, result has 13}}
  %0 = forge.reshape %x : (tensor<4x3xf32>) -> tensor<13xf32>
  return
}

// -----

func.func @reshape_dtype(%x: tensor<4x3xf32>) {
  // expected-error@+1 {{element types of operand and result must match}}
  %0 = forge.reshape %x : (tensor<4x3xf32>) -> tensor<12xf64>
  return
}

// -----

func.func @reshape_dynamic(%x: tensor<?x3xf32>) {
  // expected-error@+1 {{expects static shapes}}
  %0 = forge.reshape %x : (tensor<?x3xf32>) -> tensor<?xf32>
  return
}

// -----

func.func @im2col_shape(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{result shape does not match the windows of the input: expected 64x27}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x28xf32>
  return
}

// -----

func.func @im2col_rows(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{expected 36x27}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
  return
}

// -----

func.func @im2col_stride_rounds_down(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{expected 9x27}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x3x8x8xf32>) -> tensor<16x27xf32>
  return
}

// -----

func.func @im2col_batch_rows(%x: tensor<2x3x8x8xf32>) {
  // expected-error@+1 {{expected 128x27}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<2x3x8x8xf32>) -> tensor<64x27xf32>
  return
}

// -----

func.func @im2col_kernel_too_big(%x: tensor<1x3x2x2xf32>) {
  // expected-error@+1 {{the kernel does not fit the padded input: 3 > 2}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x2x2xf32>) -> tensor<1x27xf32>
  return
}

// -----

func.func @im2col_rank(%x: tensor<3x8x8xf32>) {
  // expected-error@+1 {{expects a rank-4 input (NCHW) and a rank-2 result}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<3x8x8xf32>) -> tensor<64x27xf32>
  return
}

// -----

func.func @im2col_result_rank(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{expects a rank-4 input (NCHW) and a rank-2 result}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<1x64x27xf32>
  return
}

// -----

func.func @im2col_dtype(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{element types of operand and result must match}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf64>
  return
}

// -----

func.func @im2col_zero_kernel(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{kernel must be at least 1}}
  %0 = forge.im2col %x {kernel = array<i64: 0, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
  return
}

// -----

func.func @im2col_zero_stride(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{strides must be at least 1}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 0>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
  return
}

// -----

func.func @im2col_negative_padding(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{padding must not be negative}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, -1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
  return
}

// -----

func.func @im2col_three_numbers(%x: tensor<1x3x8x8xf32>) {
  // expected-error@+1 {{kernel, strides and padding must have two elements each}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>) -> tensor<64x27xf32>
  return
}

// -----

func.func @im2col_dynamic(%x: tensor<?x3x8x8xf32>) {
  // expected-error@+1 {{expects static shapes}}
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<?x3x8x8xf32>) -> tensor<?x27xf32>
  return
}
