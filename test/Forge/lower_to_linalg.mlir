// RUN: forge-opt %s --convert-forge-to-linalg --split-input-file | FileCheck %s
// RUN: forge-opt %s --convert-forge-to-linalg --split-input-file | FileCheck %s --check-prefix=NOFORGE

// Every forge op becomes linalg, tensor and arith ops, and no forge op is left. (The tile
// attributes that --forge-tile wrote stay, on the compute ops, for the pass that applies them.)
// NOFORGE-NOT: = forge.

// A constant is an arith constant with the same attribute, a resource included.
// CHECK-LABEL: func.func @constants
// CHECK: arith.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
// CHECK: arith.constant dense_resource<w> : tensor<2x2xf32>
func.func @constants() -> (tensor<2xf32>, tensor<2x2xf32>) {
  %a = forge.const dense<[1.0, 2.0]> : tensor<2xf32>
  %b = forge.const dense_resource<w> : tensor<2x2xf32>
  return %a, %b : tensor<2xf32>, tensor<2x2xf32>
}

{-#
  dialect_resources: {
    builtin: {
      w: "0x040000000000803f00000040000040400000803f"
    }
  }
#-}

// -----

// A matmul starts from zeros and accumulates onto them.
// CHECK-LABEL: func.func @matmul
// CHECK: %[[ZERO:.*]] = linalg.fill ins(%{{.*}} : f32) outs(%{{.*}} : tensor<2x4xf32>)
// CHECK: linalg.matmul {forge.tile = array<i64: 2, 4, 16>} ins(%arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%[[ZERO]] : tensor<2x4xf32>) -> tensor<2x4xf32>
func.func @matmul(%x: tensor<2x3xf32>, %w: tensor<3x4xf32>) -> tensor<2x4xf32> {
  %0 = forge.matmul %x, %w {forge.tile = array<i64: 2, 4, 16>} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

// A leading batch dimension is folded into the rows (2 x 3 = 6) and unfolded again afterwards.
// CHECK-LABEL: func.func @batched_matmul
// CHECK: tensor.reshape %arg0(%{{.*}}) : (tensor<2x3x5xf32>, tensor<2xi64>) -> tensor<6x5xf32>
// CHECK: linalg.matmul ins(%{{.*}}, %arg1 : tensor<6x5xf32>, tensor<5x4xf32>)
// CHECK: tensor.reshape %{{.*}}(%{{.*}}) : (tensor<6x4xf32>, tensor<3xi64>) -> tensor<2x3x4xf32>
func.func @batched_matmul(%x: tensor<2x3x5xf32>, %w: tensor<5x4xf32>) -> tensor<2x3x4xf32> {
  %0 = forge.matmul %x, %w : (tensor<2x3x5xf32>, tensor<5x4xf32>) -> tensor<2x3x4xf32>
  return %0 : tensor<2x3x4xf32>
}

// -----

// An add reads each operand through its own indexing map: a vector is repeated along the rows
// (d1) and a dimension of size 1 always reads index 0.
// CHECK-DAG: #[[ID:.*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[ROW:.*]] = affine_map<(d0, d1) -> (d1)>
// CHECK-DAG: #[[ONE:.*]] = affine_map<(d0, d1) -> (d0, 0)>
// CHECK-LABEL: func.func @add_broadcasts
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[ROW]], #[[ID]]], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1 : tensor<2x4xf32>, tensor<4xf32>)
// CHECK: arith.addf
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[ONE]], #[[ID]]], iterator_types = ["parallel", "parallel"]} ins(%{{.*}}, %arg2 : tensor<2x4xf32>, tensor<2x1xf32>)
func.func @add_broadcasts(%x: tensor<2x4xf32>, %row: tensor<4xf32>, %col: tensor<2x1xf32>) -> tensor<2x4xf32> {
  %0 = forge.add %x, %row : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  %1 = forge.add %0, %col : (tensor<2x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  return %1 : tensor<2x4xf32>
}

// -----

// Relu is max(x, 0). maximumf, not maxnumf, so a NaN stays a NaN as it does in PyTorch.
// CHECK-LABEL: func.func @relu
// CHECK: linalg.generic
// CHECK: arith.maximumf %in, %{{.*}} : f32
func.func @relu(%x: tensor<3x3xf32>) -> tensor<3x3xf32> {
  %0 = forge.relu %x : tensor<3x3xf32>
  return %0 : tensor<3x3xf32>
}

// -----

// CHECK-LABEL: func.func @transpose_and_reshape
// CHECK: linalg.transpose ins(%arg0 : tensor<4x6xf32>) outs(%{{.*}} : tensor<6x4xf32>) permutation = [1, 0]
// CHECK: tensor.reshape %{{.*}}(%{{.*}}) : (tensor<6x4xf32>, tensor<2xi64>) -> tensor<2x12xf32>
func.func @transpose_and_reshape(%x: tensor<4x6xf32>) -> tensor<2x12xf32> {
  %0 = forge.transpose %x : (tensor<4x6xf32>) -> tensor<6x4xf32>
  %1 = forge.reshape %0 : (tensor<6x4xf32>) -> tensor<2x12xf32>
  return %1 : tensor<2x12xf32>
}

// -----

// A linear is one matmul that accumulates onto the bias, copied to every row, plus a relu if
// it has the flag. There is no separate add.
// CHECK-LABEL: func.func @linear
// CHECK: %[[BIAS:.*]] = linalg.broadcast ins(%arg2 : tensor<4xf32>) outs(%{{.*}} : tensor<2x4xf32>) dimensions = [0]
// CHECK: %[[MM:.*]] = linalg.matmul {forge.tile = array<i64: 2, 4, 16>, forge.tile_bytes = array<i64: 1, 2>} ins(%arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32>) outs(%[[BIAS]] : tensor<2x4xf32>)
// CHECK: linalg.generic {{.*}} ins(%[[MM]] : tensor<2x4xf32>)
// CHECK: arith.maximumf
// CHECK-NOT: arith.addf
func.func @linear(%x: tensor<2x3xf32>, %w: tensor<3x4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {
  %0 = forge.linear %x, %w, %b {forge.tile = array<i64: 2, 4, 16>, forge.tile_bytes = array<i64: 1, 2>, relu} : (tensor<2x3xf32>, tensor<3x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

// A linear without the flag has no relu.
// CHECK-LABEL: func.func @linear_without_relu
// CHECK: linalg.matmul
// CHECK-NOT: arith.maximumf
func.func @linear_without_relu(%x: tensor<2x3xf32>, %w: tensor<3x4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {
  %0 = forge.linear %x, %w, %b : (tensor<2x3xf32>, tensor<3x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

// A convolution pads its input with zeros, then accumulates onto the bias copied to every pixel
// of its channel (dimensions 0, 2 and 3 are the ones added). Strides become an attribute.
// CHECK-LABEL: func.func @conv
// CHECK: tensor.pad %arg0 low[0, 0, 1, 1] high[0, 0, 1, 1]
// CHECK: tensor.yield
// CHECK: tensor<1x3x8x8xf32> to tensor<1x3x10x10xf32>
// CHECK: %[[BIAS:.*]] = linalg.broadcast ins(%arg2 : tensor<4xf32>) outs(%{{.*}} : tensor<1x4x4x4xf32>) dimensions = [0, 2, 3]
// CHECK: linalg.conv_2d_nchw_fchw {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>} ins(%{{.*}}, %arg1 : tensor<1x3x10x10xf32>, tensor<4x3x3x3xf32>) outs(%[[BIAS]] : tensor<1x4x4x4xf32>)
func.func @conv(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>, %b: tensor<4xf32>) -> tensor<1x4x4x4xf32> {
  %0 = forge.conv2d %x, %w, %b {padding = array<i64: 1, 1>, strides = array<i64: 2, 2>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>, tensor<4xf32>) -> tensor<1x4x4x4xf32>
  return %0 : tensor<1x4x4x4xf32>
}

// -----

// Without a bias the convolution starts from zeros, and without padding there is no pad.
// CHECK-LABEL: func.func @conv_plain
// CHECK-NOT: tensor.pad
// CHECK: linalg.fill
// CHECK: linalg.conv_2d_nchw_fchw {{.*}} ins(%arg0, %arg1 : tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>)
func.func @conv_plain(%x: tensor<1x3x8x8xf32>, %w: tensor<4x3x3x3xf32>) -> tensor<1x4x6x6xf32> {
  %0 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x6x6xf32>
  return %0 : tensor<1x4x6x6xf32>
}

// -----

// A batch needs no special case: the convolution is batched already.
// CHECK-LABEL: func.func @conv_batch
// CHECK: linalg.conv_2d_nchw_fchw {{.*}} ins(%arg0, %arg1 : tensor<2x1x5x5xf32>, tensor<2x1x3x3xf32>) outs(%{{.*}} : tensor<2x2x3x3xf32>)
func.func @conv_batch(%x: tensor<2x1x5x5xf32>, %w: tensor<2x1x3x3xf32>) -> tensor<2x2x3x3xf32> {
  %0 = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<2x1x5x5xf32>, tensor<2x1x3x3xf32>) -> tensor<2x2x3x3xf32>
  return %0 : tensor<2x2x3x3xf32>
}

// -----

// im2col has no linalg op, so it is a generic that reads the (padded) input by index: the row
// is split into (n, oh, ow) and the column into (c, kh, kw).
// CHECK-LABEL: func.func @im2col
// CHECK: linalg.generic {indexing_maps = [#{{.*}}], iterator_types = ["parallel", "parallel"]} outs(%{{.*}} : tensor<4x8xf32>)
// CHECK: linalg.index 0
// CHECK: linalg.index 1
// CHECK: tensor.extract %arg0[%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}] : tensor<1x2x4x4xf32>
func.func @im2col(%x: tensor<1x2x4x4xf32>) -> tensor<4x8xf32> {
  %0 = forge.im2col %x {kernel = array<i64: 2, 2>, padding = array<i64: 0, 0>, strides = array<i64: 2, 2>} : (tensor<1x2x4x4xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// With padding the generic reads from a padded copy.
// CHECK-LABEL: func.func @im2col_padded
// CHECK: %[[PADDED:.*]] = tensor.pad %arg0 low[0, 0, 1, 1] high[0, 0, 1, 1]
// CHECK: tensor.extract %[[PADDED]][
func.func @im2col_padded(%x: tensor<1x1x4x4xf32>) -> tensor<16x9xf32> {
  %0 = forge.im2col %x {kernel = array<i64: 3, 3>, padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<1x1x4x4xf32>) -> tensor<16x9xf32>
  return %0 : tensor<16x9xf32>
}
