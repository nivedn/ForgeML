add_mlir_dialect_library(MLIRNpu
  NpuDialect.cpp
  NpuOps.cpp
  NpuVerifySram.cpp
  NpuPlanSram.cpp
  NpuDoubleBuffer.cpp
  ConvertForgeToNpu.cpp

  DEPENDS
  MLIRNpuOpsIncGen
  MLIRNpuOpsEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRArithDialect
  MLIRMemRefDialect
  MLIRForge
  MLIRPass
  planner
)
