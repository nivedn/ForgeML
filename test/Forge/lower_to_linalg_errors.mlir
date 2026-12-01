// RUN: forge-opt %s --convert-forge-to-linalg --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

// Only float elements are lowered (the arithmetic is addf and maximumf), and a forge op that is
// not lowered is an error, never silently left behind.

func.func @integer_add(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{failed to legalize operation 'forge.add'}}
  %0 = forge.add %a, %b : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

func.func @integer_relu(%a: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{failed to legalize operation 'forge.relu'}}
  %0 = forge.relu %a : tensor<4xi32>
  return %0 : tensor<4xi32>
}
