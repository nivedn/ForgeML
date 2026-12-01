add_mlir_dialect_library(MLIRForge
  ForgeDialect.cpp
  ForgeOps.cpp
  ForgeLiveness.cpp
  ForgePasses.cpp
  ForgeToLinalg.cpp
  ForgeApplyTiling.cpp

  DEPENDS
  MLIRForgeOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRAffineDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTensorDialect
  MLIRTensorTilingInterfaceImpl
  MLIRPass
  MLIRTransformUtils
  planner
)
