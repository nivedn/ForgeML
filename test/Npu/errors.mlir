// RUN: forge-opt %s --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

func.func @offset_past_the_end() {
  // 64 x 64 f32 is 16384 bytes: at 3145728 - 8192 it ends 8192 bytes past the SRAM.
  // expected-error@+1 {{buffer at 3137536 of 16384 bytes ends at 3153920, past the 3145728 bytes of the SRAM}}
  %0 = npu.sram.alloc {offset = 3137536 : i64} : memref<64x64xf32, 1>
  return
}

// -----

func.func @last_buffer_that_fits() {
  %0 = npu.sram.alloc {offset = 3129344 : i64} : memref<64x64xf32, 1>
  return
}

// -----

func.func @offset_not_aligned() {
  // expected-error@+1 {{offset 32 must be a non-negative multiple of 64}}
  %0 = npu.sram.alloc {offset = 32 : i64} : memref<64x64xf32, 1>
  return
}

// -----

func.func @negative_offset() {
  // expected-error@+1 {{offset -64 must be a non-negative multiple of 64}}
  %0 = npu.sram.alloc {offset = -64 : i64} : memref<64x64xf32, 1>
  return
}

// -----

func.func @alloc_in_ddr() {
  // expected-error@+1 {{result must be in the SRAM (memory space 1)}}
  %0 = npu.sram.alloc : memref<64x64xf32>
  return
}

// -----

func.func @alloc_is_f16() {
  // expected-error@+1 {{result must hold f32}}
  %0 = npu.sram.alloc : memref<64x64xf16, 1>
  return
}

// -----

func.func @alloc_is_dynamic() {
  // expected-error@+1 {{result must have a static shape, got 'memref<?x64xf32, 1>'}}
  %0 = npu.sram.alloc : memref<?x64xf32, 1>
  return
}

// -----

func.func @dma_load_window_past_the_columns(%a: memref<64x100xf32>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %buf = npu.sram.alloc : memref<64x64xf32, 1>
  // expected-error@+1 {{window of 64 columns starting at 64 is outside 'memref<64x100xf32>'}}
  npu.dma.load %a[%c0, %c64] to %buf : memref<64x100xf32> to memref<64x64xf32, 1>
  return
}

// -----

func.func @dma_store_window_past_the_rows(%c: memref<100x64xf32>) {
  %c64 = arith.constant 64 : index
  %c0 = arith.constant 0 : index
  %buf = npu.sram.alloc : memref<64x64xf32, 1>
  // expected-error@+1 {{window of 64 rows starting at 64 is outside 'memref<100x64xf32>'}}
  npu.dma.store %buf to %c[%c64, %c0] : memref<64x64xf32, 1> to memref<100x64xf32>
  return
}

// -----

func.func @dma_window_that_fits_exactly(%a: memref<64x100xf32>) {
  %c0 = arith.constant 0 : index
  %c36 = arith.constant 36 : index
  %buf = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c36] to %buf : memref<64x100xf32> to memref<64x64xf32, 1>
  return
}

// -----

func.func @dma_window_starts_before_the_matrix(%a: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  %m1 = arith.constant -1 : index
  %buf = npu.sram.alloc : memref<64x64xf32, 1>
  // expected-error@+1 {{window of 64 rows starting at -1 is outside 'memref<64x64xf32>'}}
  npu.dma.load %a[%m1, %c0] to %buf : memref<64x64xf32> to memref<64x64xf32, 1>
  return
}

// -----

func.func @dma_load_into_ddr(%a: memref<64x64xf32>, %b: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  // expected-error@+1 {{destination must be in the SRAM (memory space 1)}}
  npu.dma.load %a[%c0, %c0] to %b : memref<64x64xf32> to memref<64x64xf32>
  return
}

// -----

func.func @dma_load_from_sram() {
  %c0 = arith.constant 0 : index
  %a = npu.sram.alloc : memref<64x64xf32, 1>
  %b = npu.sram.alloc : memref<64x64xf32, 1>
  // expected-error@+1 {{source must be in DDR (memory space 0)}}
  npu.dma.load %a[%c0, %c0] to %b : memref<64x64xf32, 1> to memref<64x64xf32, 1>
  return
}

// -----

func.func @dma_of_a_vector(%a: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %b = npu.sram.alloc : memref<64xf32, 1>
  // expected-error@+1 {{source must have rank 2, got 'memref<64xf32>'}}
  npu.dma.load %a[%c0, %c0] to %b : memref<64xf32> to memref<64xf32, 1>
  return
}

// -----

func.func @dma_with_a_layout_map(%a: memref<64x64xf32, strided<[1, 64]>>) {
  %c0 = arith.constant 0 : index
  %b = npu.sram.alloc : memref<64x64xf32, 1>
  // expected-error@+1 {{source must be row-major with no layout map}}
  npu.dma.load %a[%c0, %c0] to %b : memref<64x64xf32, strided<[1, 64]>> to memref<64x64xf32, 1>
  return
}

// -----

func.func @matmul_inner_dimensions_differ() {
  %a = npu.sram.alloc : memref<32x64xf32, 1>
  %b = npu.sram.alloc : memref<32x16xf32, 1>
  %c = npu.sram.alloc : memref<32x16xf32, 1>
  // expected-error@+1 {{inner dimensions do not agree: lhs is 'memref<32x64xf32, 1>' and rhs is 'memref<32x16xf32, 1>'}}
  npu.matmul_tile %a, %b, %c : memref<32x64xf32, 1>, memref<32x16xf32, 1>, memref<32x16xf32, 1>
  return
}

// -----

func.func @matmul_output_has_the_wrong_shape() {
  %a = npu.sram.alloc : memref<32x64xf32, 1>
  %b = npu.sram.alloc : memref<64x16xf32, 1>
  %c = npu.sram.alloc : memref<16x32xf32, 1>
  // expected-error@+1 {{output must be [32, 16] for [32, 64] x [64, 16], got 'memref<16x32xf32, 1>'}}
  npu.matmul_tile %a, %b, %c : memref<32x64xf32, 1>, memref<64x16xf32, 1>, memref<16x32xf32, 1>
  return
}

// -----

func.func @matmul_that_is_not_a_multiple_of_the_array() {
  // 10 x 33 x 7 is fine: the array pads it (docs/npu-design.md, D3).
  %a = npu.sram.alloc : memref<10x7xf32, 1>
  %b = npu.sram.alloc : memref<7x33xf32, 1>
  %c = npu.sram.alloc : memref<10x33xf32, 1>
  npu.matmul_tile %a, %b, %c : memref<10x7xf32, 1>, memref<7x33xf32, 1>, memref<10x33xf32, 1>
  return
}

// -----

func.func @matmul_in_ddr(%a: memref<32x32xf32>) {
  %b = npu.sram.alloc : memref<32x32xf32, 1>
  // expected-error@+1 {{lhs must be in the SRAM (memory space 1)}}
  npu.matmul_tile %a, %b, %b : memref<32x32xf32>, memref<32x32xf32, 1>, memref<32x32xf32, 1>
  return
}

// -----

func.func @matmul_writes_its_own_input() {
  %a = npu.sram.alloc : memref<32x32xf32, 1>
  %b = npu.sram.alloc : memref<32x32xf32, 1>
  // expected-error@+1 {{output must be a different buffer from lhs and rhs}}
  npu.matmul_tile %a, %b, %a : memref<32x32xf32, 1>, memref<32x32xf32, 1>, memref<32x32xf32, 1>
  return
}

// -----

func.func @relu_with_an_operand() {
  %a = npu.sram.alloc : memref<32x32xf32, 1>
  %b = npu.sram.alloc : memref<32xf32, 1>
  // expected-error@+1 {{relu takes no operand}}
  npu.eltwise relu %a, %b : memref<32x32xf32, 1>, memref<32xf32, 1>
  return
}

// -----

func.func @bias_add_without_a_bias() {
  %a = npu.sram.alloc : memref<32x32xf32, 1>
  // expected-error@+1 {{bias_add needs the bias vector as its operand}}
  npu.eltwise bias_add %a : memref<32x32xf32, 1>
  return
}

// -----

func.func @bias_of_the_wrong_length() {
  %a = npu.sram.alloc : memref<32x32xf32, 1>
  %b = npu.sram.alloc : memref<16xf32, 1>
  // expected-error@+1 {{the bias has 16 values but the buffer has 32 columns}}
  npu.eltwise bias_add %a, %b : memref<32x32xf32, 1>, memref<16xf32, 1>
  return
}

// -----

func.func @bias_is_a_matrix_not_a_row() {
  %a = npu.sram.alloc : memref<32x32xf32, 1>
  %b = npu.sram.alloc : memref<32x32xf32, 1>
  // expected-error@+1 {{operand must be a vector or a single row, got 'memref<32x32xf32, 1>'}}
  npu.eltwise bias_add %a, %b : memref<32x32xf32, 1>, memref<32x32xf32, 1>
  return
}

// -----

func.func @bias_as_one_row_is_fine() {
  %a = npu.sram.alloc : memref<32x32xf32, 1>
  %b = npu.sram.alloc : memref<1x32xf32, 1>
  npu.eltwise bias_add %a, %b : memref<32x32xf32, 1>, memref<1x32xf32, 1>
  return
}

// -----

func.func @bias_row_of_the_wrong_length() {
  %a = npu.sram.alloc : memref<32x32xf32, 1>
  %b = npu.sram.alloc : memref<1x16xf32, 1>
  // expected-error@+1 {{the bias has 16 values but the buffer has 32 columns}}
  npu.eltwise bias_add %a, %b : memref<32x32xf32, 1>, memref<1x16xf32, 1>
  return
}
