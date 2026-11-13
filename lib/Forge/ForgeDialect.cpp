#include "Forge/ForgeDialect.h"
#include "Forge/ForgeOps.h"

using namespace forge;

#include "Forge/ForgeOpsDialect.cpp.inc"

void ForgeDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Forge/ForgeOps.cpp.inc"
      >();
}
