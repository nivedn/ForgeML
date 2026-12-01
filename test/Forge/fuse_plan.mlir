// RUN: forge-opt %s --forge-memory-plan=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=UNFUSED
// RUN: forge-opt %s --forge-fuse --forge-memory-plan=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=FUSED

// Each of matmul, add and relu makes an 8x32 f32 result: 1024 bytes. Unfused, two of them
// are always alive together (matmul+add, then add+relu), so the arena is 2048 and the
// buffers would add up to 3072. Fused, one 1024-byte buffer is all there is.
// UNFUSED: arena 2048 bytes (no reuse 3072, lower bound 2048)
// FUSED: arena 1024 bytes (no reuse 1024, lower bound 1024)
func.func @linear_relu(%x: tensor<8x10xf32>, %w: tensor<10x32xf32>, %b: tensor<32xf32>) -> tensor<8x32xf32> {
  %m = forge.matmul %x, %w : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %s = forge.add %m, %b : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %r = forge.relu %s : tensor<8x32xf32>
  return %r : tensor<8x32xf32>
}
