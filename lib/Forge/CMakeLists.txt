add_mlir_dialect_library(MLIRForge
  ForgeDialect.cpp

  DEPENDS
  MLIRForgeOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
)
