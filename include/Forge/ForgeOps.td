#ifndef FORGE_OPS
#define FORGE_OPS

include "Forge/ForgeDialect.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

class Forge_Op<string mnemonic, list<Trait> traits = []> :
    Op<Forge_Dialect, mnemonic, traits>;

def Forge_ConstOp : Forge_Op<"const", [Pure, AllTypesMatch<["value", "result"]>]> {
  let summary = "Constant tensor";
  let arguments = (ins ElementsAttr:$value);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$value attr-dict";
}

def Forge_TransposeOp : Forge_Op<"transpose", [Pure]> {
  let summary = "2-D transpose";
  let arguments = (ins AnyTensor:$input);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type($input, $result)";
  let hasVerifier = 1;
}

def Forge_MatmulOp : Forge_Op<"matmul", [Pure]> {
  let summary = "Matrix multiply";
  let arguments = (ins AnyTensor:$lhs, AnyTensor:$rhs);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Forge_AddOp : Forge_Op<"add", [Pure, ResultsBroadcastableShape, SameOperandsAndResultElementType]> {
  let summary = "Elementwise add";
  let arguments = (ins AnyTensor:$lhs, AnyTensor:$rhs);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
}

def Forge_ReluOp : Forge_Op<"relu", [Pure, SameOperandsAndResultType]> {
  let summary = "ReLU";
  let arguments = (ins AnyTensor:$input);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

#endif // FORGE_OPS
