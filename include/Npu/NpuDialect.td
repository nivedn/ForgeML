#ifndef NPU_DIALECT
#define NPU_DIALECT

include "mlir/IR/OpBase.td"

def Npu_Dialect : Dialect {
  let name = "npu";
  let summary = "The simulated NPU of docs/npu-design.md: an SRAM, a DMA engine, a matmul unit and a vector unit.";
  let cppNamespace = "::npu";
}

#endif // NPU_DIALECT
