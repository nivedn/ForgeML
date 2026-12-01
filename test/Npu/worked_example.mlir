// RUN: forge-opt %s | forge-opt | FileCheck %s
// RUN: forge-opt %s --npu-verify-sram --verify-diagnostics

// The worked example of docs/npu-design.md, two buffers: [64, 128] x [128, 64] as two K steps of
// 64. The five SRAM buffers are the layout of python/tests/npu_reference.py (A at 0 and 16384,
// B at 32768 and 49152, C at 65536), so the high-water mark is the one the reference reports.

// CHECK-LABEL: func.func @worked
// expected-remark@below {{SRAM high-water mark 81920 bytes of 3145728}}
func.func @worked(%a: memref<64x128xf32>, %b: memref<128x64xf32>, %c: memref<64x64xf32>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  // CHECK: npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  %a0 = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
  %a1 = npu.sram.alloc {offset = 16384 : i64} : memref<64x64xf32, 1>
  %b0 = npu.sram.alloc {offset = 32768 : i64} : memref<64x64xf32, 1>
  %b1 = npu.sram.alloc {offset = 49152 : i64} : memref<64x64xf32, 1>
  %acc = npu.sram.alloc {offset = 65536 : i64} : memref<64x64xf32, 1>
  // CHECK: npu.dma.load %{{.*}}[%{{.*}}, %{{.*}}] to %{{.*}} : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c0] to %a0 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c0, %c0] to %b0 : memref<128x64xf32> to memref<64x64xf32, 1>
  // CHECK: npu.matmul_tile %{{.*}}, %{{.*}}, %{{.*}} : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.matmul_tile %a0, %b0, %acc : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  npu.dma.load %a[%c0, %c64] to %a1 : memref<64x128xf32> to memref<64x64xf32, 1>
  npu.dma.load %b[%c64, %c0] to %b1 : memref<128x64xf32> to memref<64x64xf32, 1>
  // CHECK: npu.matmul_tile {{.*}} {accumulate}
  npu.matmul_tile %a1, %b1, %acc {accumulate} : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
  // CHECK: npu.dma.store %{{.*}} to %{{.*}}[%{{.*}}, %{{.*}}] : memref<64x64xf32, 1> to memref<64x64xf32>
  npu.dma.store %acc to %c[%c0, %c0] : memref<64x64xf32, 1> to memref<64x64xf32>
  return
}

// The vector unit: relu, and a bias added to every row.
// CHECK-LABEL: func.func @eltwise
func.func @eltwise() {
  %c = npu.sram.alloc : memref<64x32xf32, 1>
  %bias = npu.sram.alloc : memref<32xf32, 1>
  // CHECK: npu.eltwise bias_add %{{.*}}, %{{.*}} : memref<64x32xf32, 1>, memref<32xf32, 1>
  npu.eltwise bias_add %c, %bias : memref<64x32xf32, 1>, memref<32xf32, 1>
  // CHECK: npu.eltwise relu %{{.*}} : memref<64x32xf32, 1>
  npu.eltwise relu %c : memref<64x32xf32, 1>
  return
}
