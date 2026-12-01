#include "Npu/NpuDialect.h"
#include "Npu/NpuOps.h"

using namespace npu;

#include "Npu/NpuOpsDialect.cpp.inc"

void NpuDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Npu/NpuOps.cpp.inc"
      >();
}
