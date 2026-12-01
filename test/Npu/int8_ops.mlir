// RUN: forge-opt %s | forge-opt | FileCheck %s
// RUN: forge-opt %s --npu-plan-sram --npu-verify-sram --verify-diagnostics

// INT8 (docs/npu-design.md, T81): i8 buffers into an i32 accumulator on the matrix unit, then the
// vector unit turns the accumulator into f32 (dequantize, with a scale per column) and back into
// i8 (quantize). A buffer is 1, 4 or 4 bytes an element: the planner's sizes are 4096 bytes of i8
// for 64 x 64, 16384 for the accumulator and for the f32 result.

// CHECK-LABEL: func.func @tile
// CHECK: npu.matmul_tile %{{.*}}, %{{.*}}, %{{.*}} : memref<64x64xi8, 1>, memref<64x64xi8, 1>, memref<64x64xi32, 1>
// CHECK: npu.dequantize %{{.*}}, %{{.*}}, %{{.*}} : memref<64x64xi32, 1>, memref<1x64xf32, 1>, memref<64x64xf32, 1>
// CHECK: npu.quantize %{{.*}} to %{{.*}} {scale = 2.500000e-01 : f32} : memref<64x64xf32, 1> to memref<64x64xi8, 1>
// expected-remark@below {{SRAM plan 45312 bytes}}
// expected-remark@below {{SRAM high-water mark 45312 bytes}}
func.func @tile(%a: memref<64x64xi8>, %w: memref<64x64xi8>, %s: memref<1x64xf32>, %out: memref<64x64xi8>) {
  %c0 = arith.constant 0 : index
  %a0 = npu.sram.alloc : memref<64x64xi8, 1>
  %w0 = npu.sram.alloc : memref<64x64xi8, 1>
  %acc = npu.sram.alloc : memref<64x64xi32, 1>
  %sc = npu.sram.alloc : memref<1x64xf32, 1>
  %y = npu.sram.alloc : memref<64x64xf32, 1>
  %q = npu.sram.alloc : memref<64x64xi8, 1>
  npu.dma.load %a[%c0, %c0] to %a0 : memref<64x64xi8> to memref<64x64xi8, 1>
  npu.dma.load %w[%c0, %c0] to %w0 : memref<64x64xi8> to memref<64x64xi8, 1>
  npu.matmul_tile %a0, %w0, %acc : memref<64x64xi8, 1>, memref<64x64xi8, 1>, memref<64x64xi32, 1>
  npu.dma.load %s[%c0, %c0] to %sc : memref<1x64xf32> to memref<1x64xf32, 1>
  npu.dequantize %acc, %sc, %y : memref<64x64xi32, 1>, memref<1x64xf32, 1>, memref<64x64xf32, 1>
  npu.quantize %y to %q {scale = 0.25 : f32} : memref<64x64xf32, 1> to memref<64x64xi8, 1>
  npu.dma.store %q to %out[%c0, %c0] : memref<64x64xi8, 1> to memref<64x64xi8>
  return
}
