// RUN: forge-opt %s --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

func.func @wrong_result(%x: memref<8x8xf32>, %cols: memref<64x8xf32>) {
  // expected-error@below {{the result must be [64, 9], got 'memref<64x8xf32>'}}
  npu.host.im2col %x to %cols {image = array<i64: 1, 8, 8>, kernel = array<i64: 3, 3>, layout = "nchw", padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : memref<8x8xf32> to memref<64x8xf32>
  return
}

// -----

func.func @wrong_source_layout(%x: memref<8x8xf32>, %cols: memref<64x18xf32>) {
  // expected-error@below {{the source of a pixels image [2, 8, 8] must be [64, 2], got 'memref<8x8xf32>'}}
  npu.host.im2col %x to %cols {image = array<i64: 2, 8, 8>, kernel = array<i64: 3, 3>, layout = "pixels", padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : memref<8x8xf32> to memref<64x18xf32>
  return
}

// -----

func.func @bad_layout(%x: memref<8x8xf32>, %cols: memref<64x9xf32>) {
  // expected-error@below {{layout must be "nchw" or "pixels", got "nhwc"}}
  npu.host.im2col %x to %cols {image = array<i64: 1, 8, 8>, kernel = array<i64: 3, 3>, layout = "nhwc", padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : memref<8x8xf32> to memref<64x9xf32>
  return
}

// -----

func.func @kernel_too_big(%x: memref<2x2xf32>, %cols: memref<1x25xf32>) {
  // expected-error@below {{the kernel [5, 5] does not fit the padded image}}
  npu.host.im2col %x to %cols {image = array<i64: 1, 2, 2>, kernel = array<i64: 5, 5>, layout = "nchw", padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : memref<2x2xf32> to memref<1x25xf32>
  return
}

// -----

func.func @stride_zero(%x: memref<8x8xf32>, %cols: memref<64x9xf32>) {
  // expected-error@below {{strides values must be at least 1, got 0}}
  npu.host.im2col %x to %cols {image = array<i64: 1, 8, 8>, kernel = array<i64: 3, 3>, layout = "nchw", padding = array<i64: 1, 1>, strides = array<i64: 0, 1>} : memref<8x8xf32> to memref<64x9xf32>
  return
}

// -----

func.func @in_the_sram(%x: memref<8x8xf32, 1>, %cols: memref<64x9xf32>) {
  // expected-error@below {{source must be in DDR (memory space 0), got 'memref<8x8xf32, 1>'}}
  npu.host.im2col %x to %cols {image = array<i64: 1, 8, 8>, kernel = array<i64: 3, 3>, layout = "nchw", padding = array<i64: 1, 1>, strides = array<i64: 1, 1>} : memref<8x8xf32, 1> to memref<64x9xf32>
  return
}

// -----

func.func @to_nchw_wrong(%pix: memref<64x2xf32>, %out: memref<8x8xf32>) {
  // expected-error@below {{the result must be [16, 8], got 'memref<8x8xf32>'}}
  npu.host.to_nchw %pix to %out {image = array<i64: 2, 8, 8>} : memref<64x2xf32> to memref<8x8xf32>
  return
}
