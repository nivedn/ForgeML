// Real weights from the importer (Inputs/real_weights.mlir): two resources (the 20-value
// weights of the two layers), a splat (the first bias) and a written-out bias. They must survive
// every pass, and the resources must keep their exact bytes.

// RUN: forge-opt %S/Inputs/real_weights.mlir | forge-opt | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: forge-opt %S/Inputs/real_weights.mlir --forge-fuse | FileCheck %s --check-prefix=FUSED
// RUN: forge-opt %S/Inputs/real_weights.mlir --forge-pipeline=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=PIPELINE

// Printed and parsed again, nothing about the constants changes. Both weights are the same 80
// bytes: the alignment header 04000000, then -1.25, -1.125, -1.0, ... in little-endian f32.
// ROUNDTRIP: forge.const dense_resource<p_0_weight> : tensor<4x5xf32>
// ROUNDTRIP: forge.const dense<0.000000e+00> : tensor<4xf32>
// ROUNDTRIP: forge.const dense_resource<p_2_weight> : tensor<5x4xf32>
// ROUNDTRIP: forge.const dense<[-3.125000e-01, -1.875000e-01, -6.250000e-02, 6.250000e-02, 1.875000e-01]> : tensor<5xf32>
// ROUNDTRIP: p_0_weight: "0x040000000000A0BF000090BF000080BF000060BF000040BF000020BF000000BF0000C0BE000080BE000000BE000000000000003E0000803E0000C03E0000003F0000203F0000403F0000603F0000803F0000903F",
// ROUNDTRIP-NEXT: p_2_weight: "0x040000000000A0BF000090BF000080BF000060BF000040BF000020BF000000BF0000C0BE000080BE000000BE000000000000003E0000803E0000C03E0000003F0000203F0000403F0000603F0000803F0000903F"

// Fusion rewrites the ops around the weights and leaves the weights alone.
// FUSED: forge.const dense_resource<p_0_weight> : tensor<4x5xf32>
// FUSED: forge.linear %arg0, %{{.*}}, %{{.*}} {relu}
// FUSED: p_0_weight: "0x04000000
// FUSED: p_2_weight: "0x04000000

// The whole pipeline works on constants of every kind. The weights are outside the arena
// (decision D2): only the transposed copies and the linear results are planned.
// PIPELINE: arena 188 bytes (no reuse 268, lower bound 188)
// PIPELINE: p_0_weight: "0x04000000
// PIPELINE: p_2_weight: "0x04000000
