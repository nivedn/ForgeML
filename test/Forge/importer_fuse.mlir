// Fusion on real importer output (see Inputs/). Expected results are worked out by hand.

// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-fuse | FileCheck %s --check-prefix=LAYERS
// RUN: forge-opt %S/Inputs/two_output.mlir --forge-fuse | FileCheck %s --check-prefix=TWOOUT
// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-fuse --forge-memory-plan=alignment=1 --mlir-print-op-on-diagnostic=false 2>&1 | FileCheck %s --check-prefix=PLAN

// Both layers fuse; the relu between them becomes a flag. The transposes stay.
// LAYERS: %[[T0:.*]] = forge.transpose
// LAYERS: %[[L1:.*]] = forge.linear %arg0, %[[T0]], %{{.*}} {relu}
// LAYERS: %[[T1:.*]] = forge.transpose
// LAYERS: %[[L2:.*]] = forge.linear %[[L1]], %[[T1]], %{{.*}} :
// LAYERS-NOT: forge.matmul
// LAYERS-NOT: forge.add
// LAYERS-NOT: forge.relu
// LAYERS: return %[[L2]]

// The add result is returned as well as read by the relu, so the relu stays separate.
// TWOOUT: %[[L:.*]] = forge.linear
// TWOOUT-NOT: {relu}
// TWOOUT: %[[R:.*]] = forge.relu %[[L]]
// TWOOUT: return %[[R]], %[[L]]

// Fusing removes the matmul/add/relu intermediates: 2688 bytes of buffers drop to 1536,
// and the arena stays at the lower bound, 1152 (the first transpose and linear are alive together).
// PLAN: arena 1152 bytes (no reuse 1536, lower bound 1152)
