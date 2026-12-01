add_mlir_dialect_library(MLIRForge
  ForgeDialect.cpp
  ForgeOps.cpp
  ForgeLiveness.cpp
  ForgePasses.cpp
  ForgeQuantize.cpp
  ForgeToLinalg.cpp
  ForgeApplyTiling.cpp
  ForgeVectorize.cpp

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
  MLIRVectorDialect
  MLIRVectorTransforms
  MLIRPass
  MLIRTransformUtils
  planner
)
