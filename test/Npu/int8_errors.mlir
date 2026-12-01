// RUN: forge-opt %s --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

func.func @mixed_matmul(%a: memref<8x8xi8, 1>, %b: memref<8x8xf32, 1>, %c: memref<8x8xi32, 1>) {
  // expected-error@below {{operands must be f32 with an f32 output, or i8 with an i32 output}}
  npu.matmul_tile %a, %b, %c : memref<8x8xi8, 1>, memref<8x8xf32, 1>, memref<8x8xi32, 1>
  return
}

// -----

func.func @i8_into_i8(%a: memref<8x8xi8, 1>, %b: memref<8x8xi8, 1>, %c: memref<8x8xi8, 1>) {
  // expected-error@below {{output must hold f32 or i32}}
  npu.matmul_tile %a, %b, %c : memref<8x8xi8, 1>, memref<8x8xi8, 1>, memref<8x8xi8, 1>
  return
}

// -----

func.func @f32_into_i32(%a: memref<8x8xf32, 1>, %b: memref<8x8xf32, 1>, %c: memref<8x8xi32, 1>) {
  // expected-error@below {{operands must be f32 with an f32 output, or i8 with an i32 output}}
  npu.matmul_tile %a, %b, %c : memref<8x8xf32, 1>, memref<8x8xf32, 1>, memref<8x8xi32, 1>
  return
}

// -----

func.func @load_changes_type(%a: memref<8x8xf32>, %b: memref<8x8xi8, 1>) {
  %c0 = arith.constant 0 : index
  // expected-error@below {{source and destination must hold the same type}}
  npu.dma.load %a[%c0, %c0] to %b : memref<8x8xf32> to memref<8x8xi8, 1>
  return
}

// -----

func.func @dequantize_a_float(%x: memref<8x8xf32, 1>, %s: memref<1x8xf32, 1>, %y: memref<8x8xf32, 1>) {
  // expected-error@below {{input must hold i32}}
  npu.dequantize %x, %s, %y : memref<8x8xf32, 1>, memref<1x8xf32, 1>, memref<8x8xf32, 1>
  return
}

// -----

func.func @dequantize_wrong_scales(%x: memref<8x8xi32, 1>, %s: memref<1x4xf32, 1>, %y: memref<8x8xf32, 1>) {
  // expected-error@below {{there are 4 scales but the input has 8 columns}}
  npu.dequantize %x, %s, %y : memref<8x8xi32, 1>, memref<1x4xf32, 1>, memref<8x8xf32, 1>
  return
}

// -----

func.func @quantize_bad_scale(%x: memref<8x8xf32, 1>, %q: memref<8x8xi8, 1>) {
  // expected-error@below {{the scale must be a finite number greater than zero, got 0}}
  npu.quantize %x to %q {scale = 0.0 : f32} : memref<8x8xf32, 1> to memref<8x8xi8, 1>
  return
}

// -----

func.func @quantize_into_f32(%x: memref<8x8xf32, 1>, %q: memref<8x8xf32, 1>) {
  // expected-error@below {{output must hold i8}}
  npu.quantize %x to %q {scale = 1.0 : f32} : memref<8x8xf32, 1> to memref<8x8xf32, 1>
  return
}
