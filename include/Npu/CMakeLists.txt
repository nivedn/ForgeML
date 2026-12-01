add_mlir_dialect(NpuOps npu)

set(LLVM_TARGET_DEFINITIONS NpuOps.td)
mlir_tablegen(NpuOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(NpuOpsEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRNpuOpsEnumsIncGen)
