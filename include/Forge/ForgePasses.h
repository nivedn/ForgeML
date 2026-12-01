#ifndef FORGE_FORGEPASSES_H
#define FORGE_FORGEPASSES_H

#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace forge {

// Registers every forge pass, so forge-opt can run them by name.
void registerForgePasses();

// Rewrites the matmuls and linears that have constant weights as int8 (--forge-quantize), T80.
void registerQuantizePass();

// The lowering of the forge dialect to linalg, tensor and arith (--convert-forge-to-linalg).
std::unique_ptr<mlir::Pass> createConvertForgeToLinalgPass();

// Turns forge.tile on a linalg.matmul into loops (--forge-apply-tiling), after the lowering.
std::unique_ptr<mlir::Pass> createApplyTilingPass();

// Vectorizes the linalg ops that --forge-apply-tiling gave vector sizes (--forge-vectorize).
std::unique_ptr<mlir::Pass> createVectorizePass();

} // namespace forge

#endif // FORGE_FORGEPASSES_H
