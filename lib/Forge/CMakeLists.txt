add_mlir_dialect_library(MLIRForge
  ForgeDialect.cpp
  ForgeOps.cpp
  ForgeLiveness.cpp
  ForgePasses.cpp
  ForgeToLinalg.cpp

  DEPENDS
  MLIRForgeOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRPass
  MLIRTransformUtils
  planner
)
