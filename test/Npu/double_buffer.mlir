// RUN: forge-opt %s --npu-double-buffer --split-input-file | FileCheck %s
// RUN: forge-opt %s --npu-double-buffer --npu-double-buffer --split-input-file | FileCheck %s
// RUN: forge-opt %s --npu-double-buffer --npu-plan-sram --npu-verify-sram --split-input-file 2>/dev/null | FileCheck %s --check-prefix=PLAN

// The second K step of the worked example allocates and loads after the first matmul (the order
// the lowering writes). After the pass its slices are allocated and loaded BEFORE that matmul, so
// they are alive together with the first step's: four buffers and the accumulator, 81,920 bytes
// where the plain order has 49,152, and 3,348 cycles instead of 3,636 (docs/npu-design.md).
// The second run of the pass changes nothing.

// CHECK-LABEL: func.func @two_steps
// CHECK: %[[A0:.*]] = npu.sram.alloc
// CHECK: %[[B0:.*]] = npu.sram.alloc
// CHECK: %[[ACC:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg0[%c0, %c0] to %[[A0]]
// CHECK: npu.dma.load %arg1[%c0, %c0] to %[[B0]]
// CHECK: %[[A1:.*]] = npu.sram.alloc
// CHECK: %[[B1:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg0[%c0, %c64] to %[[A1]]
// CHECK: npu.dma.load %arg1[%c64, %c0] to %[[B1]]
// CHECK: npu.matmul_tile %[[A0]], %[[B0]], %[[ACC]] :
// CHECK: npu.matmul_tile %[[A1]], %[[B1]], %[[ACC]] {accumulate}
// CHECK: npu.dma.store %[[ACC]]
// PLAN-LABEL: func.func @two_steps
// PLAN-SAME: npu.sram_peak = 81920
func.func @two_steps(%a: memref<64x128xf32>, %b: memref<128x64xf32>, %c: memref<64x64xf32>) {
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

// Two output tiles. The second tile's accumulator and slices come before the first tile's matmul,
// and so before the store of the first tile: the second tile can compute while the first is
// stored, because its accumulator is another buffer. The index constant that the second tile
// defines in the middle of the program (as the lowering does) moves to the top with the others.

// CHECK-LABEL: func.func @two_tiles
// CHECK: arith.constant 0 : index
// CHECK-NEXT: arith.constant 64 : index
// CHECK: %[[ACC0:.*]] = npu.sram.alloc
// CHECK: %[[A0:.*]] = npu.sram.alloc
// CHECK: %[[B0:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg0[%c0, %c0] to %[[A0]]
// CHECK: npu.dma.load %arg1[%c0, %c0] to %[[B0]]
// CHECK: %[[ACC1:.*]] = npu.sram.alloc
// CHECK: %[[A1:.*]] = npu.sram.alloc
// CHECK: %[[B1:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg0[%c0, %c0] to %[[A1]]
// CHECK: npu.dma.load %arg1[%c0, %c64] to %[[B1]]
// CHECK: npu.matmul_tile %[[A0]], %[[B0]], %[[ACC0]]
// CHECK: npu.dma.store %[[ACC0]] to %arg2[%c0, %c0]
// CHECK: npu.matmul_tile %[[A1]], %[[B1]], %[[ACC1]]
// CHECK: npu.dma.store %[[ACC1]] to %arg2[%c0, %c64]
// PLAN-LABEL: func.func @two_tiles
// PLAN-SAME: npu.sram_peak = 98304
func.func @two_tiles(%a: memref<64x64xf32>, %b: memref<64x128xf32>, %c: memref<64x128xf32>) {
  %c0 = arith.constant 0 : index
  %acc0 = npu.sram.alloc : memref<64x64xf32, 1>
  %a0 = npu.sram.alloc : memref<64x64xf32, 1>
  %b0 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c0] to %a0 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c0, %c0] to %b0 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a0, %b0, %acc0 : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %acc0 to %c[%c0, %c0] : memref<64x64xf32, 1> to memref<64x128xf32>
  %c64 = arith.constant 64 : index
  %acc1 = npu.sram.alloc : memref<64x64xf32, 1>
  %a1 = npu.sram.alloc : memref<64x64xf32, 1>
  %b1 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c0] to %a1 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c0, %c64] to %b1 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a1, %b1, %acc1 : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %acc1 to %c[%c0, %c64] : memref<64x64xf32, 1> to memref<64x128xf32>
  return
}

// -----

// A load that reads bytes an earlier store wrote must stay behind that store. Here the second
// layer reads what the first layer stored in %mid: its A slice does not move (nor does its
// buffer), while its B slice, read from a weight nobody writes, does.

// CHECK-LABEL: func.func @reads_what_was_stored
// CHECK: %[[C1:.*]] = npu.sram.alloc
// CHECK: %[[A1:.*]] = npu.sram.alloc
// CHECK: %[[B1:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg0[%c0, %c0] to %[[A1]]
// CHECK: npu.dma.load %arg1[%c0, %c0] to %[[B1]]
// CHECK: %[[C2:.*]] = npu.sram.alloc
// CHECK: %[[B2:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg2[%c0, %c0] to %[[B2]]
// CHECK: npu.matmul_tile %[[A1]], %[[B1]], %[[C1]]
// CHECK: npu.dma.store %[[C1]] to %[[MID:.*]][%c0, %c0]
// CHECK: %[[A2:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %[[MID]][%c0, %c0] to %[[A2]]
// CHECK: npu.matmul_tile %[[A2]], %[[B2]], %[[C2]]
func.func @reads_what_was_stored(%x: memref<64x64xf32>, %w: memref<64x64xf32>, %w2: memref<64x64xf32>, %out: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  %mid = memref.alloc() : memref<64x64xf32>
  %c1 = npu.sram.alloc : memref<64x64xf32, 1>
  %a1 = npu.sram.alloc : memref<64x64xf32, 1>
  %b1 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %x[%c0, %c0] to %a1 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.dma.load %w[%c0, %c0] to %b1 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a1, %b1, %c1 : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %c1 to %mid[%c0, %c0] : memref<64x64xf32, 1> to memref<64x64xf32>
  %c2 = npu.sram.alloc : memref<64x64xf32, 1>
  %a2 = npu.sram.alloc : memref<64x64xf32, 1>
  %b2 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %mid[%c0, %c0] to %a2 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.dma.load %w2[%c0, %c0] to %b2 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a2, %b2, %c2 : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %c2 to %out[%c0, %c0] : memref<64x64xf32, 1> to memref<64x64xf32>
  return
}

// -----

// The windows are compared, not just the matrices: this store writes columns 0 to 63 of %mid and
// the next load reads columns 64 to 127, so the load may go ahead of the store.

// CHECK-LABEL: func.func @other_columns
// CHECK: npu.sram.alloc
// CHECK: npu.sram.alloc
// CHECK: npu.sram.alloc
// CHECK: npu.dma.load %arg0
// CHECK: npu.dma.load %arg1
// CHECK: npu.sram.alloc
// CHECK: npu.dma.load %[[MID:.*]][%c0, %c64]
// CHECK: npu.matmul_tile
// CHECK: npu.dma.store %{{.*}} to %[[MID]][%c0, %c0]
func.func @other_columns(%x: memref<64x64xf32>, %w: memref<64x64xf32>, %out: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %mid = memref.alloc() : memref<64x128xf32>
  %c1 = npu.sram.alloc : memref<64x64xf32, 1>
  %a1 = npu.sram.alloc : memref<64x64xf32, 1>
  %b1 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %x[%c0, %c0] to %a1 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.dma.load %w[%c0, %c0] to %b1 : memref<64x64xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a1, %b1, %c1 : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %c1 to %mid[%c0, %c0] : memref<64x64xf32, 1> to memref<64x128xf32>
  %a2 = npu.sram.alloc : memref<64x64xf32, 1>
  npu.dma.load %mid[%c0, %c64] to %a2 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.matmul_tile %a2, %b1, %c1 : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.store %c1 to %out[%c0, %c0] : memref<64x64xf32, 1> to memref<64x64xf32>
  return
}

// -----

// The bias row of a tile is loaded for the vector unit, after the last matmul; it goes ahead of
// that matmul like any other load, and the vector ops stay where they are.

// CHECK-LABEL: func.func @bias_row
// CHECK: %[[C:.*]] = npu.sram.alloc
// CHECK: %[[A:.*]] = npu.sram.alloc
// CHECK: %[[B:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg0
// CHECK: npu.dma.load %arg1
// CHECK: %[[BIAS:.*]] = npu.sram.alloc
// CHECK: npu.dma.load %arg2[%c0, %c0] to %[[BIAS]]
// CHECK: npu.matmul_tile %[[A]], %[[B]], %[[C]]
// CHECK: npu.eltwise bias_add %[[C]], %[[BIAS]]
// CHECK: npu.eltwise relu %[[C]]
// CHECK: npu.dma.store %[[C]]
func.func @bias_row(%x: memref<16x16xf32>, %w: memref<16x16xf32>, %bias: memref<1x16xf32>, %out: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %c = npu.sram.alloc : memref<16x16xf32, 1>
  %a = npu.sram.alloc : memref<16x16xf32, 1>
  %b = npu.sram.alloc : memref<16x16xf32, 1>
  npu.dma.load %x[%c0, %c0] to %a : memref<16x16xf32> to memref<16x16xf32, 1>
  npu.dma.load %w[%c0, %c0] to %b : memref<16x16xf32> to memref<16x16xf32, 1>
  npu.matmul_tile %a, %b, %c : memref<16x16xf32, 1>, memref<16x16xf32, 1>, memref<16x16xf32, 1>
  %bs = npu.sram.alloc : memref<1x16xf32, 1>
  npu.dma.load %bias[%c0, %c0] to %bs : memref<1x16xf32> to memref<1x16xf32, 1>
  npu.eltwise bias_add %c, %bs : memref<16x16xf32, 1>, memref<1x16xf32, 1>
  npu.eltwise relu %c : memref<16x16xf32, 1>
  npu.dma.store %c to %out[%c0, %c0] : memref<16x16xf32, 1> to memref<16x16xf32>
  return
}
