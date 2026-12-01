// RUN: forge-opt %s --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

func.func @not_f32(%x: tensor<4xi32>) -> tensor<4xi8> {
  // expected-error@below {{expects an f32 operand}}
  %q = forge.quantize %x {scale = [1.0 : f32]} : (tensor<4xi32>) -> tensor<4xi8>
  return %q : tensor<4xi8>
}

// -----

func.func @not_i8(%x: tensor<4xf32>) -> tensor<4xi16> {
  // expected-error@below {{expects an i8 result}}
  %q = forge.quantize %x {scale = [1.0 : f32]} : (tensor<4xf32>) -> tensor<4xi16>
  return %q : tensor<4xi16>
}

// -----

func.func @zero_scale(%x: tensor<4xf32>) -> tensor<4xi8> {
  // expected-error@below {{every scale must be a finite number greater than zero, got 0}}
  %q = forge.quantize %x {scale = [0.0 : f32]} : (tensor<4xf32>) -> tensor<4xi8>
  return %q : tensor<4xi8>
}

// -----

func.func @negative_scale(%x: tensor<4xf32>) -> tensor<4xi8> {
  // expected-error@below {{every scale must be a finite number greater than zero}}
  %q = forge.quantize %x {scale = [-1.0 : f32]} : (tensor<4xf32>) -> tensor<4xi8>
  return %q : tensor<4xi8>
}

// -----

func.func @one_scale_with_axis(%x: tensor<4xf32>) -> tensor<4xi8> {
  // expected-error@below {{a single scale quantizes the whole tensor: remove the axis}}
  %q = forge.quantize %x {scale = [1.0 : f32], axis = 0 : i64} : (tensor<4xf32>) -> tensor<4xi8>
  return %q : tensor<4xi8>
}

// -----

func.func @many_scales_without_axis(%x: tensor<2xf32>) -> tensor<2xi8> {
  // expected-error@below {{per-channel scales need an axis}}
  %q = forge.quantize %x {scale = [1.0 : f32, 2.0 : f32]} : (tensor<2xf32>) -> tensor<2xi8>
  return %q : tensor<2xi8>
}

// -----

func.func @wrong_number_of_scales(%x: tensor<2x5xf32>) -> tensor<2x5xi8> {
  // expected-error@below {{has 3 scales but dimension 0 has 2 elements}}
  %q = forge.quantize %x {scale = [1.0 : f32, 2.0 : f32, 3.0 : f32], axis = 0 : i64} : (tensor<2x5xf32>) -> tensor<2x5xi8>
  return %q : tensor<2x5xi8>
}

// -----

func.func @axis_out_of_range(%x: tensor<2xf32>) -> tensor<2xi8> {
  // expected-error@below {{axis 1 is out of range for rank 1}}
  %q = forge.quantize %x {scale = [1.0 : f32, 2.0 : f32], axis = 1 : i64} : (tensor<2xf32>) -> tensor<2xi8>
  return %q : tensor<2xi8>
}

// -----

func.func @dequantize_an_f32(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@below {{expects an i8 or i32 operand}}
  %y = forge.dequantize %x {scale = [1.0 : f32]} : (tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

func.func @dequantize_to_i32(%q: tensor<4xi8>) -> tensor<4xi32> {
  // expected-error@below {{expects an f32 result}}
  %y = forge.dequantize %q {scale = [1.0 : f32]} : (tensor<4xi8>) -> tensor<4xi32>
  return %y : tensor<4xi32>
}

// -----

func.func @qmatmul_floats(%a: tensor<2x3xf32>, %b: tensor<3x2xi8>) -> tensor<2x2xi32> {
  // expected-error@below {{expects i8 operands}}
  %c = forge.qmatmul %a, %b : (tensor<2x3xf32>, tensor<3x2xi8>) -> tensor<2x2xi32>
  return %c : tensor<2x2xi32>
}

// -----

func.func @qmatmul_wrong_result_type(%a: tensor<2x3xi8>, %b: tensor<3x2xi8>) -> tensor<2x2xi8> {
  // expected-error@below {{expects an i32 result}}
  %c = forge.qmatmul %a, %b : (tensor<2x3xi8>, tensor<3x2xi8>) -> tensor<2x2xi8>
  return %c : tensor<2x2xi8>
}

// -----

func.func @qmatmul_inner(%a: tensor<2x3xi8>, %b: tensor<4x2xi8>) -> tensor<2x2xi32> {
  // expected-error@below {{inner dimensions do not agree: lhs has 3, rhs has 4}}
  %c = forge.qmatmul %a, %b : (tensor<2x3xi8>, tensor<4x2xi8>) -> tensor<2x2xi32>
  return %c : tensor<2x2xi32>
}

// -----

// 127 * 127 * 133144 = 2,147,479,576 fits in an i32 (the limit); 133145 of them does not.
func.func @qmatmul_could_overflow(%a: tensor<1x133145xi8>, %b: tensor<133145x1xi8>) -> tensor<1x1xi32> {
  // expected-error@below {{an inner dimension of 133145 could overflow the i32 accumulator (the limit is 133144)}}
  %c = forge.qmatmul %a, %b : (tensor<1x133145xi8>, tensor<133145x1xi8>) -> tensor<1x1xi32>
  return %c : tensor<1x1xi32>
}

// -----

// ... and at the limit it is accepted: no error expected.
func.func @qmatmul_at_the_limit(%a: tensor<1x133144xi8>, %b: tensor<133144x1xi8>) -> tensor<1x1xi32> {
  %c = forge.qmatmul %a, %b : (tensor<1x133144xi8>, tensor<133144x1xi8>) -> tensor<1x1xi32>
  return %c : tensor<1x1xi32>
}
