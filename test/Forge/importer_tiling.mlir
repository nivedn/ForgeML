// Tiling and vectorizing real importer output with tiles that leave remainders
// (Inputs/ragged_mlp.mlir: Linear(40, 48), ReLU, Linear(48, 20) on a 40 x 40 input, with real
// weights). A budget of 4096 bytes makes --forge-tile choose 16 x 16 x 16 for both layers.

// RUN: forge-opt %S/Inputs/ragged_mlp.mlir --forge-pipeline="budget=4096 acc-budget=4096" --convert-forge-to-linalg --forge-apply-tiling | FileCheck %s --check-prefix=LOOPS
// RUN: forge-opt %S/Inputs/ragged_mlp.mlir --forge-pipeline="budget=4096 acc-budget=4096" --convert-forge-to-linalg --forge-apply-tiling --forge-vectorize | FileCheck %s --check-prefix=VECTORS
// RUN: forge-opt %S/Inputs/ragged_mlp.mlir --forge-pipeline="budget=4096 acc-budget=4096" | FileCheck %s --check-prefix=TILES

// The tile pass chose 16 x 16 x 16 for both linears.
// TILES: forge.linear {{.*}} forge.tile = array<i64: 16, 16, 16>, forge.tile_bytes = array<i64: 4096, 1024>, relu}
// TILES: forge.linear {{.*}} forge.tile = array<i64: 16, 16, 16>, forge.tile_bytes = array<i64: 4096, 1024>}

// Layer 1 is 40 x 40 times 40 x 48: M and K leave 8 over (40 = 2 x 16 + 8), N divides (48 = 3 x 16).
// Layer 2 is 40 x 48 times 48 x 20: M and N leave a remainder (N: 20 = 16 + 4), K divides (3 x 16).
// LOOPS-DAG: #[[R40:.*]] = affine_map<(d0) -> (-d0 + 40, 16)>
// LOOPS-DAG: #[[R20:.*]] = affine_map<(d0) -> (-d0 + 20, 16)>
// LOOPS-DAG: %[[C40:.*]] = arith.constant 40 : index
// LOOPS-DAG: %[[C48:.*]] = arith.constant 48 : index
// LOOPS-DAG: %[[C20:.*]] = arith.constant 20 : index
// LOOPS-DAG: %[[C16:.*]] = arith.constant 16 : index
// LOOPS: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// LOOPS: scf.for %{{.*}} = %{{.*}} to %[[C48]] step %[[C16]]
// LOOPS: affine.min #[[R40]]
// LOOPS: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// LOOPS: affine.min #[[R40]]
// LOOPS: linalg.matmul
// LOOPS: arith.maximumf
// LOOPS: scf.for %{{.*}} = %{{.*}} to %[[C40]] step %[[C16]]
// LOOPS: scf.for %{{.*}} = %{{.*}} to %[[C20]] step %[[C16]]
// LOOPS: affine.min #[[R40]]
// LOOPS: affine.min #[[R20]]
// LOOPS: scf.for %{{.*}} = %{{.*}} to %[[C48]] step %[[C16]]
// LOOPS-NOT: affine.min
// LOOPS: linalg.matmul
// LOOPS-NOT: arith.maximumf

// Vectors: every matmul tile is a 16 x 16 contraction. The ragged slices are masked. Layer 1
// ends in the relu on a 16 x 16 vector; layer 2, which has none, does not.
// VECTORS: vector.create_mask
// VECTORS: vector.mask {{.*}} { vector.contract {{.*}} } : vector<16x16x16xi1> -> vector<16x16xf32>
// VECTORS: arith.maximumf %{{.*}}, %{{.*}} : vector<16x16xf32>
// VECTORS: vector.mask {{.*}} { vector.contract {{.*}} } : vector<16x16x16xi1> -> vector<16x16xf32>
// VECTORS-NOT: arith.maximumf
