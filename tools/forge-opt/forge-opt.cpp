#include "Forge/ForgeDialect.h"
#include "Forge/ForgePasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  forge::registerForgePasses();
  mlir::DialectRegistry registry;
  registry.insert<forge::ForgeDialect, mlir::func::FuncDialect>();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Forge optimizer driver\n", registry));
}
