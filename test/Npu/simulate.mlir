// RUN: forge-npu-sim %S/worked_example.mlir | FileCheck %s
// RUN: not forge-npu-sim %s --entry unplanned 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: forge-npu-sim %S/worked_example.mlir --int8-k=1 | FileCheck %s
// RUN: not forge-npu-sim %S/worked_example.mlir --int8-k=0 2>&1 | FileCheck %s --check-prefix=K0

// The worked example of docs/npu-design.md with two buffers, on the simulator: 3,348 cycles (the
// note), 81,920 bytes of SRAM, and the four loads and two matmuls where the note puts them. The
// arguments are zero (no --in files), which changes no time.

// CHECK: "cycles": 3348
// CHECK-SAME: "busy": {"dma": 3060, "mxu": 576, "vpu": 0, "host": 0}
// CHECK-SAME: "dma_bytes": 81920
// CHECK-SAME: "macs": 524288
// CHECK-SAME: "sram_peak": 81920
// CHECK: {"op": "load", "engine": "dma", "origin": "", "start": 0, "end": 612
// CHECK: {"op": "load", "engine": "dma", "origin": "", "start": 612, "end": 1224
// CHECK: {"op": "mm", "engine": "mxu", "origin": "", "start": 1224, "end": 1512
// CHECK: {"op": "mm", "engine": "mxu", "origin": "", "start": 2448, "end": 2736
// CHECK: {"op": "store", "engine": "dma", "origin": "", "start": 2736, "end": 3348

// The worked example is f32, so the int8 rate does not touch it (--int8-k, T82); the flag must
// be at least 1.

// K0: --int8-k must be at least 1

// A program the SRAM planner has not seen has no addresses to run at.

// ERR: an sram.alloc has no offset: run --npu-plan-sram first
func.func @unplanned(%a: memref<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %b = npu.sram.alloc : memref<4x4xf32, 1>
  npu.dma.load %a[%c0, %c0] to %b : memref<4x4xf32> to memref<4x4xf32, 1>
  return
}
