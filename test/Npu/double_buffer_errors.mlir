// RUN: forge-opt %s --npu-double-buffer --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

// The pass moves buffers before the planner has placed them; a program that has offsets was
// planned for the order it had.

func.func @planned(%a: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  // expected-error@below {{already has an offset: run --npu-double-buffer before --npu-plan-sram}}
  %b = npu.sram.alloc {offset = 0 : i64} : memref<16x16xf32, 1>
  npu.dma.load %a[%c0, %c0] to %b : memref<16x16xf32> to memref<16x16xf32, 1>
  return
}

// -----

// An op the pass does not know could read or write anything, so it does not guess.

func.func @unknown(%a: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  // expected-error@below {{--npu-double-buffer does not know how to order arith.addi}}
  %x = arith.addi %c0, %c0 : index
  return
}
