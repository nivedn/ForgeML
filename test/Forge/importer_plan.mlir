// The files in Inputs/ are real importer output (python/tests checks they stay in sync).
// Expected numbers below are worked out by hand, in bytes.

// RUN: forge-opt %S/Inputs/two_layer.mlir --forge-memory-plan=alignment=1 | FileCheck %s --check-prefix=LAYERS
// RUN: forge-opt %S/Inputs/two_output.mlir --forge-memory-plan=alignment=1 | FileCheck %s --check-prefix=TWOOUT
// RUN: forge-opt %S/Inputs/two_output.mlir --forge-memory-plan | FileCheck %s --check-prefix=TWOOUT64
// RUN: forge-opt %S/Inputs/input_and_result.mlir --forge-memory-plan=alignment=1 | FileCheck %s --check-prefix=INRES
// RUN: forge-opt %S/Inputs/same_value_twice.mlir --forge-memory-plan=alignment=1 | FileCheck %s --check-prefix=TWICE

// Two linear layers with a relu between. Sizes: transpose 640, matmul/add/relu 512,
// transpose 256, matmul/add 128. At op 1 the first transpose and matmul are alive: 1152,
// which is the lower bound, and the planner reaches it (no reuse would be 2688).
// LAYERS: attributes {forge.arena_alignment = 1 : i64, forge.arena_size = 1152 : i64}
// LAYERS-NOT: forge.const{{.*}}forge.offset
// LAYERS: forge.transpose {{.*}} {forge.offset = 0 : i64, forge.size = 640 : i64}
// LAYERS: forge.matmul {{.*}} {forge.offset = 640 : i64, forge.size = 512 : i64}
// LAYERS: forge.add {{.*}} {forge.offset = 0 : i64, forge.size = 512 : i64}
// LAYERS: forge.relu {{.*}} {forge.offset = 512 : i64, forge.size = 512 : i64}
// LAYERS: forge.transpose {{.*}} {forge.offset = 0 : i64, forge.size = 256 : i64}
// LAYERS: forge.matmul {{.*}} {forge.offset = 256 : i64, forge.size = 128 : i64}
// LAYERS: forge.add {{.*}} {forge.offset = 0 : i64, forge.size = 128 : i64}

// Two outputs, one of them (%4, the add) also read by the relu. Both are returned, so both
// live to the end and cannot share space with each other.
// TWOOUT: attributes {forge.arena_alignment = 1 : i64, forge.arena_size = 288 : i64}
// TWOOUT: forge.transpose {{.*}} {forge.offset = 0 : i64, forge.size = 160 : i64}
// TWOOUT: forge.matmul {{.*}} {forge.offset = 160 : i64, forge.size = 128 : i64}
// TWOOUT: forge.add {{.*}} {forge.offset = 0 : i64, forge.size = 128 : i64}
// TWOOUT: forge.relu {{.*}} {forge.offset = 128 : i64, forge.size = 128 : i64}

// The 160-byte transpose rounds up to 192 at the default alignment of 64.
// TWOOUT64: attributes {forge.arena_alignment = 64 : i64, forge.arena_size = 320 : i64}
// TWOOUT64: forge.transpose {{.*}} {forge.offset = 0 : i64, forge.size = 160 : i64}
// TWOOUT64: forge.matmul {{.*}} {forge.offset = 192 : i64, forge.size = 128 : i64}
// TWOOUT64: forge.add {{.*}} {forge.offset = 0 : i64, forge.size = 128 : i64}
// TWOOUT64: forge.relu {{.*}} {forge.offset = 128 : i64, forge.size = 128 : i64}

// Returning the argument as well as a result: the argument is external, only the relu is planned.
// INRES: attributes {forge.arena_alignment = 1 : i64, forge.arena_size = 320 : i64}
// INRES: forge.relu {{.*}} {forge.offset = 0 : i64, forge.size = 320 : i64}

// The same value returned twice is planned once.
// TWICE: attributes {forge.arena_alignment = 1 : i64, forge.arena_size = 320 : i64}
// TWICE: forge.relu {{.*}} {forge.offset = 0 : i64, forge.size = 320 : i64}
