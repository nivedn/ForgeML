// RUN: forge-opt %s --npu-plan-sram --npu-verify-sram --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false
// RUN: forge-opt %s --npu-plan-sram --npu-verify-sram --split-input-file 2>/dev/null | FileCheck %s

// The memory planner on the SRAM buffers of the worked example of docs/npu-design.md. Its
// result depends on the ORDER of the program, because a buffer is alive from its sram.alloc to
// its last use and a dead buffer's bytes are reused at once.

// Each K step allocates after the matmul of the one before: A and B of the second step get the
// addresses of the first. That is single buffering (3,636 cycles in the note), 49,152 bytes.

// CHECK-LABEL: func.func @single_buffered
// CHECK-SAME: npu.sram_peak = 49152
// CHECK: sram.alloc {offset = 0 : i64}
// CHECK: sram.alloc {offset = 16384 : i64}
// CHECK: sram.alloc {offset = 32768 : i64}
// CHECK: sram.alloc {offset = 0 : i64}
// CHECK: sram.alloc {offset = 16384 : i64}
// expected-remark@below {{SRAM plan 49152 bytes (no reuse 81920, lower bound 49152, SRAM 3145728)}}
// expected-remark@below {{SRAM high-water mark 49152 bytes of 3145728}}
func.func @single_buffered(%a: memref<64x128xf32>, %b: memref<128x64xf32>, %c: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %a0 = npu.sram.alloc : memref<64x64xf32, 1>
  %b0 = npu.sram.alloc : memref<64x64xf32, 1>
  %acc = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c0] to %a0 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c0, %c0] to %b0 : memref<128x64xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a0, %b0, %acc : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  %a1 = npu.sram.alloc : memref<64x64xf32, 1>
  %b1 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c64] to %a1 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c64, %c0] to %b1 : memref<128x64xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a1, %b1, %acc {accumulate} : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %acc to %c[%c0, %c0] : memref<64x64xf32, 1> to memref<64x64xf32>
  return
}

// -----

// The loads of the second step come before the first matmul: all four slices are alive at once
// and get four addresses. That is double buffering (3,348 cycles), 81,920 bytes with the C tile.

// CHECK-LABEL: func.func @prefetched
// CHECK-SAME: npu.sram_peak = 81920
// CHECK: sram.alloc {offset = 0 : i64}
// CHECK: sram.alloc {offset = 16384 : i64}
// CHECK: sram.alloc {offset = 32768 : i64}
// CHECK: sram.alloc {offset = 49152 : i64}
// CHECK: sram.alloc {offset = 65536 : i64}
// expected-remark@below {{SRAM plan 81920 bytes (no reuse 81920, lower bound 81920, SRAM 3145728)}}
// expected-remark@below {{SRAM high-water mark 81920 bytes of 3145728}}
func.func @prefetched(%a: memref<64x128xf32>, %b: memref<128x64xf32>, %c: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %a0 = npu.sram.alloc : memref<64x64xf32, 1>
  %b0 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c0] to %a0 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c0, %c0] to %b0 : memref<128x64xf32> to memref<64x64xf32, 1>
  %a1 = npu.sram.alloc : memref<64x64xf32, 1>
  %b1 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c64] to %a1 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c64, %c0] to %b1 : memref<128x64xf32> to memref<64x64xf32, 1>
  %acc = npu.sram.alloc : memref<64x64xf32, 1>
  npu.matmul_tile %a0, %b0, %acc : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.matmul_tile %a1, %b1, %acc {accumulate} : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %acc to %c[%c0, %c0] : memref<64x64xf32, 1> to memref<64x64xf32>
  return
}

// -----

// Planning again replaces the offsets that are there, and gives the same plan.

// CHECK-LABEL: func.func @replanned
// CHECK: sram.alloc {offset = 0 : i64}
// CHECK: sram.alloc {offset = 16384 : i64}
// expected-remark@below {{SRAM plan 32768 bytes (no reuse 32768, lower bound 32768, SRAM 3145728)}}
// expected-remark@below {{SRAM high-water mark 32768 bytes of 3145728}}
func.func @replanned() {
  %a = npu.sram.alloc {offset = 1048576 : i64} : memref<64x64xf32, 1>
  %b = npu.sram.alloc {offset = 2097152 : i64} : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  npu.eltwise relu %b : memref<64x64xf32, 1>
  return
}

// -----

// A buffer nobody reads is still placed for the op that allocates it.

// CHECK-LABEL: func.func @never_used
// CHECK: sram.alloc {offset = 0 : i64}
// CHECK: sram.alloc {offset = 16384 : i64}
// expected-remark@below {{SRAM plan 32768 bytes (no reuse 32768, lower bound 32768, SRAM 3145728)}}
// expected-remark@below {{SRAM high-water mark 32768 bytes of 3145728}}
func.func @never_used() {
  %a = npu.sram.alloc : memref<64x64xf32, 1>
  %b = npu.sram.alloc : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  return
}

// -----

// Sizes round up to 64 bytes: two 17-float buffers are 128 bytes each, not 68.

// CHECK-LABEL: func.func @rounded_up
// CHECK: sram.alloc {offset = 0 : i64}
// CHECK: sram.alloc {offset = 128 : i64}
// expected-remark@below {{SRAM plan 256 bytes (no reuse 256, lower bound 256, SRAM 3145728)}}
// expected-remark@below {{SRAM high-water mark 256 bytes of 3145728}}
func.func @rounded_up() {
  %a = npu.sram.alloc : memref<1x17xf32, 1>
  %b = npu.sram.alloc : memref<1x17xf32, 1>
  npu.eltwise relu %a : memref<1x17xf32, 1>
  npu.eltwise relu %b : memref<1x17xf32, 1>
  return
}

// -----

// The whole SRAM, exactly: three buffers of 1 MiB alive at once.

// CHECK-LABEL: func.func @exactly_the_sram
// CHECK-SAME: npu.sram_peak = 3145728
// expected-remark@below {{SRAM plan 3145728 bytes (no reuse 3145728, lower bound 3145728, SRAM 3145728)}}
// expected-remark@below {{SRAM high-water mark 3145728 bytes of 3145728}}
func.func @exactly_the_sram() {
  %a = npu.sram.alloc : memref<512x512xf32, 1>
  %b = npu.sram.alloc : memref<512x512xf32, 1>
  %c = npu.sram.alloc : memref<512x512xf32, 1>
  npu.eltwise relu %a : memref<512x512xf32, 1>
  npu.eltwise relu %b : memref<512x512xf32, 1>
  npu.eltwise relu %c : memref<512x512xf32, 1>
  return
}

// -----

// A function with no buffers has nothing to plan.

// CHECK-LABEL: func.func @none
// CHECK-NOT: npu.sram_peak
func.func @none() {
  return
}
