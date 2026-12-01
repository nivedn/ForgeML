// RUN: forge-opt %s --npu-plan-sram --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false

// Four 1 MiB buffers alive at once: no plan can fit, and the message says so.
// expected-error@below {{the SRAM plan needs 4194304 bytes and the SRAM has 3145728: even the best possible plan needs 4194304 (the most bytes alive at once)}}
func.func @cannot_fit() {
  %a = npu.sram.alloc : memref<512x512xf32, 1>
  %b = npu.sram.alloc : memref<512x512xf32, 1>
  %c = npu.sram.alloc : memref<512x512xf32, 1>
  %d = npu.sram.alloc : memref<512x512xf32, 1>
  npu.eltwise relu %a : memref<512x512xf32, 1>
  npu.eltwise relu %b : memref<512x512xf32, 1>
  npu.eltwise relu %c : memref<512x512xf32, 1>
  npu.eltwise relu %d : memref<512x512xf32, 1>
  return
}

// -----

// Five buffers whose best layout is 2,949,120 bytes. Greedy by size, which places the two 2.25 MiB
// buffers first, ends at 3,538,944: over the SRAM, though a plan that fits exists. The error does
// not claim otherwise.
// expected-error@below {{the SRAM plan needs 3538944 bytes and the SRAM has 3145728: a plan of 2949120 bytes is not ruled out, but the greedy planner did not find it}}
func.func @greedy_misses() {
  %b0 = npu.sram.alloc : memref<768x768xf32, 1>
  %b1 = npu.sram.alloc : memref<384x384xf32, 1>
  npu.eltwise relu %b0 : memref<768x768xf32, 1>
  %b2 = npu.sram.alloc : memref<384x384xf32, 1>
  npu.eltwise relu %b1 : memref<384x384xf32, 1>
  %b3 = npu.sram.alloc : memref<768x768xf32, 1>
  npu.eltwise relu %b3 : memref<768x768xf32, 1>
  %b4 = npu.sram.alloc : memref<384x768xf32, 1>
  npu.eltwise relu %b4 : memref<384x768xf32, 1>
  npu.eltwise relu %b2 : memref<384x384xf32, 1>
  return
}

// -----

// One buffer bigger than the SRAM on its own.
// expected-error@below {{the SRAM plan needs 4194304 bytes and the SRAM has 3145728: even the best possible plan needs 4194304}}
func.func @one_buffer_too_big() {
  %a = npu.sram.alloc : memref<1024x1024xf32, 1>
  npu.eltwise relu %a : memref<1024x1024xf32, 1>
  return
}

// -----

func.func @inside_a_loop() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    // expected-error@+1 {{sram.alloc must be directly in the function body, not in a nested region}}
    %a = npu.sram.alloc : memref<64x64xf32, 1>
    npu.eltwise relu %a : memref<64x64xf32, 1>
  }
  return
}
