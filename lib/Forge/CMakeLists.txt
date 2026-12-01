add_mlir_dialect_library(MLIRForge
  ForgeDialect.cpp
  ForgeOps.cpp
  ForgeLiveness.cpp
  ForgePasses.cpp

  DEPENDS
  MLIRForgeOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRPass
  MLIRTransformUtils
  planner
)
