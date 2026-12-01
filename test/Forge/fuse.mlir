// RUN: forge-opt %s --forge-fuse --split-input-file | FileCheck %s
// Running it twice must change nothing more.
// RUN: forge-opt %s --forge-fuse --forge-fuse --split-input-file | FileCheck %s

// matmul + add becomes one linear.
// CHECK-LABEL: func.func @matmul_add
// CHECK: forge.linear %arg0, %arg1, %arg2 : (tensor<8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
// CHECK-NOT: forge.matmul
// CHECK-NOT: forge.add
func.func @matmul_add(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  return %s : tensor<8x32xf32>
}

// -----

// With a relu after it, all three become one linear with the relu flag.
// CHECK-LABEL: func.func @matmul_add_relu
// CHECK: forge.linear %arg0, %arg1, %arg2 {relu}
// CHECK-NOT: forge.relu
// CHECK-NOT: forge.matmul
func.func @matmul_add_relu(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %r = forge.relu %s : tensor<8x32xf32>
  return %r : tensor<8x32xf32>
}

// -----

// A leading batch dimension is fine.
// CHECK-LABEL: func.func @batched
// CHECK: forge.linear %arg0, %arg1, %arg2 {relu} : (tensor<4x8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<4x8x32xf32>
func.func @batched(%x: tensor<4x8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<4x8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<4x8x10xf32>, tensor<10x32xf32>) -> tensor<4x8x32xf32>
  %s = forge.add %m, %b : (tensor<4x8x32xf32>, tensor<32xf32>) -> tensor<4x8x32xf32>
  %r = forge.relu %s : tensor<4x8x32xf32>
  return %r : tensor<4x8x32xf32>
}

// -----

// The matmul result is used twice, so the matmul has to run anyway: no fusion.
// CHECK-LABEL: func.func @matmul_has_other_user
// CHECK: %[[M:.*]] = forge.matmul
// CHECK: forge.add %[[M]]
// CHECK-NOT: forge.linear
func.func @matmul_has_other_user(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> (tensor<8x32xf32>, tensor<8x32xf32>) {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  return %s, %m : tensor<8x32xf32>, tensor<8x32xf32>
}

// -----

// The add result is also returned: the relu may not be folded into the linear, or the
// returned value would change.
// CHECK-LABEL: func.func @add_has_other_user
// CHECK: %[[L:.*]] = forge.linear %arg0, %arg1, %arg2 :
// CHECK-NOT: {relu}
// CHECK: %[[R:.*]] = forge.relu %[[L]]
// CHECK: return %[[R]], %[[L]]
func.func @add_has_other_user(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> (tensor<8x32xf32>, tensor<8x32xf32>) {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %r = forge.relu %s : tensor<8x32xf32>
  return %r, %s : tensor<8x32xf32>, tensor<8x32xf32>
}

// -----

// A bias that is a full matrix, not a vector, is not what forge.linear takes.
// CHECK-LABEL: func.func @bias_not_a_vector
// CHECK: forge.matmul
// CHECK: forge.add
// CHECK-NOT: forge.linear
func.func @bias_not_a_vector(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<8x32xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %b : (tensor<8x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
  return %s : tensor<8x32xf32>
}

// -----

// A square matrix whose first dimension happens to equal N is still not a vector.
// CHECK-LABEL: func.func @bias_square_matrix
// CHECK: forge.add
// CHECK-NOT: forge.linear
func.func @bias_square_matrix(%x: tensor<32x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %m = forge.matmul %x, %w : (tensor<32x10xf32>, tensor<10x32xf32>) -> tensor<32x32xf32>
  %s = forge.add %m, %b : (tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>
  return %s : tensor<32x32xf32>
}

// -----

// A length-1 bias broadcasts, but is not a bias of length N.
// CHECK-LABEL: func.func @bias_wrong_length
// CHECK: forge.add
// CHECK-NOT: forge.linear
func.func @bias_wrong_length(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<1xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %b : (tensor<8x32xf32>, tensor<1xf32>) -> tensor<8x32xf32>
  return %s : tensor<8x32xf32>
}

// -----

// Only add(matmul, bias) is recognised, not add(bias, matmul). Known limit.
// CHECK-LABEL: func.func @commuted_add
// CHECK: forge.add
// CHECK-NOT: forge.linear
func.func @commuted_add(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %b, %m : (tensor<32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
  return %s : tensor<8x32xf32>
}

// -----

// The add reads the matmul result twice. The second operand is then a matrix, not a bias
// vector, so nothing is fused.
// CHECK-LABEL: func.func @matmul_added_to_itself
// CHECK: forge.matmul
// CHECK: forge.add
// CHECK-NOT: forge.linear
func.func @matmul_added_to_itself(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %m : (tensor<8x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
  return %s : tensor<8x32xf32>
}

// -----

// A relu straight after a matmul (no add) is left alone.
// CHECK-LABEL: func.func @relu_after_matmul
// CHECK: forge.matmul
// CHECK: forge.relu
// CHECK-NOT: forge.linear
func.func @relu_after_matmul(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %r = forge.relu %m : tensor<8x32xf32>
  return %r : tensor<8x32xf32>
}

// -----

// Two linears in a row, each with its own relu: both fuse, and the relu in between is absorbed.
// CHECK-LABEL: func.func @two_layers
// CHECK: %[[A:.*]] = forge.linear %arg0, %arg1, %arg2 {relu}
// CHECK: forge.linear %[[A]], %arg3, %arg4 {relu}
// CHECK-NOT: forge.relu
func.func @two_layers(%x: tensor<8x10xf32>, %w1: tensor<10x16xf32>, %b1: tensor<16xf32>, %w2: tensor<16x4xf32>, %b2: tensor<4xf32>) -> tensor<8x4xf32> {
  %m1 = forge.matmul %x, %w1 : (tensor<8x10xf32>, tensor<10x16xf32>) -> tensor<8x16xf32>
  %s1 = forge.add %m1, %b1 : (tensor<8x16xf32>, tensor<16xf32>) -> tensor<8x16xf32>
  %r1 = forge.relu %s1 : tensor<8x16xf32>
  %m2 = forge.matmul %r1, %w2 : (tensor<8x16xf32>, tensor<16x4xf32>) -> tensor<8x4xf32>
  %s2 = forge.add %m2, %b2 : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  %r2 = forge.relu %s2 : tensor<8x4xf32>
  return %r2 : tensor<8x4xf32>
}

// -----

// A relu after a linear that already has the relu flag is redundant and is absorbed.
// CHECK-LABEL: func.func @relu_after_relu_linear
// CHECK: forge.linear %arg0, %arg1, %arg2 {relu}
// CHECK-NOT: forge.relu
func.func @relu_after_relu_linear(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<8x32xf32> {
  %l = forge.linear %x, %w, %b {relu} : (tensor<8x10xf32>, tensor<10x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %r = forge.relu %l : tensor<8x32xf32>
  return %r : tensor<8x32xf32>
}
