#ifndef FORGE_DIALECT
#define FORGE_DIALECT

include "mlir/IR/OpBase.td"

def Forge_Dialect : Dialect {
  let name = "forge";
  let summary = "ForgeML's graph-level tensor dialect.";
  let cppNamespace = "::forge";
}

#endif // FORGE_DIALECT
