#ifndef NPU_NPUOPS_H
#define NPU_NPUOPS_H

#include "Npu/NpuDialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"

#include "Npu/NpuOpsEnums.h.inc"

#define GET_OP_CLASSES
#include "Npu/NpuOps.h.inc"

namespace npu {
// Bytes of one element of a buffer: f32 and i32 are 4, i8 is 1.
inline int64_t elementBytes(mlir::Type t) { return (t.getIntOrFloatBitWidth() + 7) / 8; }
} // namespace npu

#endif // NPU_NPUOPS_H
