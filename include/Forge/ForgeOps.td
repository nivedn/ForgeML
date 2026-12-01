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

def Forge_LinearOp : Forge_Op<"linear", [Pure]> {
  let summary = "Fused matmul, bias add and optional relu";
  let description = [{
    `result = input x weight + bias`, followed by relu when the `relu` unit
    attribute is present. `weight` is already laid out as [K, N], the way
    `forge.matmul` takes its right-hand side, so a `forge.transpose` of a
    PyTorch weight comes before it. `bias` is a vector of length N.
  }];
  let arguments = (ins AnyTensor:$input, AnyTensor:$weight, AnyTensor:$bias, UnitAttr:$relu);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input `,` $weight `,` $bias attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Forge_Conv2DOp : Forge_Op<"conv2d", [Pure]> {
  let summary = "2-D convolution on NCHW input with an OIHW weight";
  let description = [{
    `result[n, o, y, x] = bias[o] + sum over c, i, j of
    input[n, c, y*sh + i - ph, x*sw + j - pw] * weight[o, c, i, j]`, where positions outside
    the input read as zero. This is PyTorch's cross-correlation (the kernel is not flipped).
    `input` is [N, C, H, W], `weight` is [O, C, KH, KW], `bias` is an optional vector of length O.
    `strides` is [sh, sw] and `padding` is [ph, pw], applied to both sides. There is no
    dilation and no grouping: every channel of the input feeds every output channel.
  }];
  let arguments = (ins AnyTensor:$input, AnyTensor:$weight, Optional<AnyTensor>:$bias,
                       DenseI64ArrayAttr:$strides, DenseI64ArrayAttr:$padding);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input `,` $weight (`,` $bias^)? attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def Forge_ReshapeOp : Forge_Op<"reshape", [Pure]> {
  let summary = "Same elements, same row-major order, another shape";
  let arguments = (ins AnyTensor:$input);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type($input, $result)";
  let hasVerifier = 1;
}

def Forge_Im2ColOp : Forge_Op<"im2col", [Pure]> {
  let summary = "Lay out every sliding window of an NCHW tensor as one row";
  let description = [{
    For an input [N, C, H, W], a kernel [KH, KW], strides [sh, sw] and padding [ph, pw], the
    result has one row per output position and one column per kernel element:

    `result[(n*OH + oh)*OW + ow, (c*KH + kh)*KW + kw] = input[n, c, oh*sh + kh - ph, ow*sw + kw - pw]`

    where positions outside the input read as zero, `OH = (H + 2*ph - KH) / sh + 1` and likewise
    for `OW`. The result is [N*OH*OW, C*KH*KW]. Columns run over (c, kh, kw), the order in which
    an OIHW weight flattens to [O, C*KH*KW]; that is what lets a matmul with the weight compute
    the convolution.
  }];
  let arguments = (ins AnyTensor:$input, DenseI64ArrayAttr:$kernel,
                       DenseI64ArrayAttr:$strides, DenseI64ArrayAttr:$padding);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type($input, $result)";
  let hasVerifier = 1;
}

#endif // FORGE_OPS
