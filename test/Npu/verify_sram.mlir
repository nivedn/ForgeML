// RUN: forge-opt %s --npu-verify-sram --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

// Alive together and one byte apart is fine; alive together and sharing a byte is not.

// expected-remark@below {{SRAM high-water mark 32768 bytes of 3145728}}
func.func @side_by_side() {
  %a = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  %b = npu.sram.alloc {offset = 16384 : i64} : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  npu.eltwise relu %b : memref<64x64xf32, 1>
  return
}

// -----

func.func @overlap() {
  // expected-note@+1 {{the other buffer}}
  %a = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  // expected-error@+1 {{buffer at 8192 (16384 bytes) overlaps a buffer that is alive at the same time, at 0 (16384 bytes)}}
  %b = npu.sram.alloc {offset = 8192 : i64} : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  npu.eltwise relu %b : memref<64x64xf32, 1>
  return
}

// -----

// The same two offsets are fine when the first buffer is dead before the second is allocated:
// this is the reuse the memory planner will do, and what single buffering looks like.
// expected-remark@below {{SRAM high-water mark 16384 bytes of 3145728}}
func.func @reuse_after_the_last_use() {
  %a = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  %b = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  npu.eltwise relu %b : memref<64x64xf32, 1>
  return
}

// -----

// A buffer is alive until its last use, even if a later op only touches it through a region.
func.func @still_alive_at_its_last_use() {
  // expected-note@+1 {{the other buffer}}
  %a = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  // expected-error@+1 {{overlaps a buffer that is alive at the same time}}
  %b = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  npu.eltwise relu %b : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  return
}

// -----

// Offsets are 64-byte aligned and sizes are rounded up to 64: a 17-float buffer is 128 bytes.
func.func @sizes_are_rounded_up() {
  // expected-note@+1 {{the other buffer}}
  %a = npu.sram.alloc {offset = 0 : i64} : memref<1x17xf32, 1>
  // expected-error@+1 {{buffer at 64 (128 bytes) overlaps a buffer that is alive at the same time, at 0 (128 bytes)}}
  %b = npu.sram.alloc {offset = 64 : i64} : memref<1x17xf32, 1>
  npu.eltwise relu %a : memref<1x17xf32, 1>
  npu.eltwise relu %b : memref<1x17xf32, 1>
  return
}

// -----

// Without offsets there is no layout to check, only the bytes alive at once: 3 x 1 MiB fit, a
// fourth does not.
func.func @too_much_alive_at_once() {
  %a = npu.sram.alloc : memref<512x512xf32, 1>
  %b = npu.sram.alloc : memref<512x512xf32, 1>
  %c = npu.sram.alloc : memref<512x512xf32, 1>
  // expected-error@+1 {{the 4 buffers alive here need 4194304 bytes, and the SRAM has 3145728}}
  %d = npu.sram.alloc : memref<512x512xf32, 1>
  npu.eltwise relu %a : memref<512x512xf32, 1>
  npu.eltwise relu %b : memref<512x512xf32, 1>
  npu.eltwise relu %c : memref<512x512xf32, 1>
  npu.eltwise relu %d : memref<512x512xf32, 1>
  return
}

// -----

func.func @three_megabytes_exactly_is_enough() {
  %a = npu.sram.alloc : memref<512x512xf32, 1>
  %b = npu.sram.alloc : memref<512x512xf32, 1>
  %c = npu.sram.alloc : memref<512x512xf32, 1>
  npu.eltwise relu %a : memref<512x512xf32, 1>
  npu.eltwise relu %b : memref<512x512xf32, 1>
  npu.eltwise relu %c : memref<512x512xf32, 1>
  return
}

// -----

func.func @some_offsets_and_not_others() {
  %a = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  // expected-error@+1 {{has no offset, but other buffers of this function have one}}
  %b = npu.sram.alloc : memref<64x64xf32, 1>
  npu.eltwise relu %a : memref<64x64xf32, 1>
  npu.eltwise relu %b : memref<64x64xf32, 1>
  return
}
