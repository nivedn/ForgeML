// T47: the Triton source forge-triton emits from tiled forge IR. These tests read the text; that it
// computes the right numbers is checked against torch in gpu/tests/test_codegen.py.

// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-fuse --forge-tile | forge-triton - | FileCheck %s --check-prefix=TWO
// RUN: forge-opt %s --forge-fuse --forge-tile="budget=4096 acc-budget=4096" | forge-triton - | FileCheck %s --check-prefix=LOOP
// RUN: forge-opt %s --forge-fuse | not forge-triton - 2>&1 | FileCheck %s --check-prefix=NOTILE
// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-tile | forge-triton - | FileCheck %s --check-prefix=UNFUSED
// RUN: not forge-triton %S/Inputs/conv_net.mlir 2>&1 | FileCheck %s --check-prefix=CONV

// The two-layer model, 8 x 10 times 10 x 16, then 8 x 16 times 16 x 4. The tile is the whole problem,
// raised to 16 for tl.dot, so the masks are the ones of the rows (8 of 16), of K in the first layer
// (10 of 16) and of N in the second (4 of 16). The first layer has the relu, the second does not, and
// there is no K loop: one step.
// TWO: def forge_linear_0(
// TWO-NOT: for k in range
// TWO: mask=(rm < 8)[:, None] & (rk < 10)[None, :]
// TWO: input_precision="ieee"
// TWO: tl.maximum(acc, 0.0)
// TWO: def forge_linear_0_run(
// TWO: forge_linear_0[(1, 1)]
// TWO: def forge_linear_1(
// TWO-NOT: tl.maximum
// TWO: mask=(rn < 4)[None, :]
// TWO: def main(arg0, c0, c1, c2, c3):
// TWO: v1 = forge_linear_0_run(arg0, v0, c1)
// TWO: v3 = forge_linear_1_run(v1, v2, c3)

// A K that is cut into steps: 100 x 50 times 50 x 70 with a tight budget gives the tile [16, 16, 16]. The
// loop has four steps, the grid 7 x 5, and bias and relu come after the loop, not in it (decision D5).
// LOOP: for k in range(0, 50, 16):
// LOOP: acc = tl.dot(a, b, acc
// LOOP: bias = tl.load
// LOOP: tl.maximum(acc, 0.0)
// LOOP: forge_linear_0[(7, 5)]
// LOOP-NOT: tl.maximum{{.*}}for k

// An op without a tile is an error that says what to run, and nothing is printed.
// NOTILE: no forge.tile on this op; run --forge-tile first
// NOTILE-NOT: import torch

// Without --forge-fuse the matmul has no bias: no bias load, None for the pointer; add and relu are torch.
// UNFUSED: def forge_matmul_0(
// UNFUSED-NOT: bias
// UNFUSED: forge_matmul_0[(1, 1)](x, w, None
// UNFUSED: torch.relu(

// CONV: forge.conv2d is not supported

func.func @main(%x: tensor<100x50xf32>) -> tensor<100x70xf32> {
  %w = forge.const dense<0.0> : tensor<70x50xf32>
  %b = forge.const dense<0.0> : tensor<70xf32>
  %wt = forge.transpose %w : (tensor<70x50xf32>) -> tensor<50x70xf32>
  %y = forge.matmul %x, %wt : (tensor<100x50xf32>, tensor<50x70xf32>) -> tensor<100x70xf32>
  %z = forge.add %y, %b : (tensor<100x70xf32>, tensor<70xf32>) -> tensor<100x70xf32>
  %r = forge.relu %z : tensor<100x70xf32>
  return %r : tensor<100x70xf32>
}
