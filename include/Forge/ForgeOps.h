#ifndef FORGE_FORGEOPS_H
#define FORGE_FORGEOPS_H

#include "Forge/ForgeDialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "Forge/ForgeOps.h.inc"

#endif // FORGE_FORGEOPS_H
