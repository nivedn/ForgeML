#ifndef NPU_OPS
#define NPU_OPS

include "Npu/NpuDialect.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"

// A memref in memory space 1 is a buffer in the SRAM; memory space 0 (none written) is DDR.

class Npu_Op<string mnemonic, list<Trait> traits = []> :
    Op<Npu_Dialect, mnemonic, traits>;

def Npu_EltwiseRelu : I32EnumAttrCase<"Relu", 0, "relu">;
def Npu_EltwiseBiasAdd : I32EnumAttrCase<"BiasAdd", 1, "bias_add">;
def Npu_EltwiseKind : I32EnumAttr<"EltwiseKind", "what the vector unit computes",
                                  [Npu_EltwiseRelu, Npu_EltwiseBiasAdd]> {
  let cppNamespace = "::npu";
}

def Npu_SramAllocOp : Npu_Op<"sram.alloc"> {
  let summary = "A buffer in the SRAM";
  let description = [{
    `offset` is the byte address of the buffer in the SRAM. The memory planner (T69) sets it; until
    then the op has none. Offset and size are multiples of 64, and the buffer must end inside the
    3 MiB of the SRAM.
  }];
  let arguments = (ins OptionalAttr<I64Attr>:$offset);
  let results = (outs AnyMemRef:$buffer);
  let assemblyFormat = "attr-dict `:` type($buffer)";
  let hasVerifier = 1;
}

def Npu_DmaLoadOp : Npu_Op<"dma.load"> {
  let summary = "Copies a window of a DDR matrix into an SRAM buffer";
  let description = [{
    The window starts at row `row`, column `col` of `source` and has the shape of `destination`.
    On the machine it is one two-dimensional transfer: `rows` rows of `row_bytes`, `stride` bytes
    apart in DDR (the width of `source`), packed in the SRAM.
  }];
  let arguments = (ins AnyMemRef:$source, Index:$row, Index:$col, AnyMemRef:$destination);
  let assemblyFormat = "$source `[` $row `,` $col `]` `to` $destination attr-dict `:` type($source) `to` type($destination)";
  let hasVerifier = 1;
}

def Npu_DmaStoreOp : Npu_Op<"dma.store"> {
  let summary = "Copies an SRAM buffer into a window of a DDR matrix";
  let arguments = (ins AnyMemRef:$source, AnyMemRef:$destination, Index:$row, Index:$col);
  let assemblyFormat = "$source `to` $destination `[` $row `,` $col `]` attr-dict `:` type($source) `to` type($destination)";
  let hasVerifier = 1;
}

def Npu_MatmulTileOp : Npu_Op<"matmul_tile"> {
  let summary = "output [m, n] (+)= lhs [m, k] x rhs [k, n], all in the SRAM";
  let description = [{
    With the `accumulate` unit attribute the product is added to what `output` holds; without it
    `output` is overwritten. Any m, n and k are allowed: the array works in blocks of 32 x 32 and
    pads the rest (docs/npu-design.md, decision D3).
  }];
  let arguments = (ins AnyMemRef:$lhs, AnyMemRef:$rhs, AnyMemRef:$output, UnitAttr:$accumulate);
  let assemblyFormat = "$lhs `,` $rhs `,` $output attr-dict `:` type($lhs) `,` type($rhs) `,` type($output)";
  let hasVerifier = 1;
}

def Npu_EltwiseOp : Npu_Op<"eltwise"> {
  let summary = "The vector unit, in place on an SRAM buffer";
  let description = [{
    `relu` replaces every element of `buffer` by its maximum with 0. `bias_add` adds the vector
    `operand` (one value per column) to every row of `buffer`.
  }];
  let arguments = (ins Npu_EltwiseKind:$kind, AnyMemRef:$buffer, Optional<AnyMemRef>:$operand);
  let assemblyFormat = "$kind $buffer (`,` $operand^)? attr-dict `:` type($buffer) (`,` type($operand)^)?";
  let hasVerifier = 1;
}

// INT8 (T81). The matrix unit multiplies i8 buffers into an i32 accumulator, and the vector unit
// turns the accumulator back into numbers: `dequantize` (i32 times a scale per column, as f32) and
// `quantize` (f32 to i8, round half to even, as `forge.quantize`). A buffer is f32, i8 or i32 and
// its size is its element count times 4, 1 or 4 bytes.

def Npu_DequantizeOp : Npu_Op<"dequantize"> {
  let summary = "The vector unit: an i32 accumulator times a scale per column, as f32";
  let description = [{
    `output[m, n] = f32(input[m, n]) * scale[n]`. `scale` is a vector or a single row of f32 values,
    one per column, loaded into the SRAM; `output` is another buffer from `input`.
  }];
  let arguments = (ins AnyMemRef:$input, AnyMemRef:$scale, AnyMemRef:$output);
  let assemblyFormat = "$input `,` $scale `,` $output attr-dict `:` type($input) `,` type($scale) `,` type($output)";
  let hasVerifier = 1;
}

def Npu_QuantizeOp : Npu_Op<"quantize"> {
  let summary = "The vector unit: f32 to i8, round(clamp(x / scale, -127, 127)), half to even";
  let arguments = (ins AnyMemRef:$input, AnyMemRef:$output, F32Attr:$scale);
  let assemblyFormat = "$input `to` $output attr-dict `:` type($input) `to` type($output)";
  let hasVerifier = 1;
}

// The two ops below run on the host CPU, not on the NPU (docs/npu-design.md, "T79"). The NPU has
// no gathering DMA, so the im2col matrix of a convolution is built in DDR by the host and the NPU
// loads tiles of it like any other matrix. They take no NPU time; the simulator waits for the DMA
// that wrote what they read and makes later DMA wait for what they write, and counts the bytes
// they write apart from the DMA bytes. Images are single (N = 1) and f32.

def Npu_HostIm2ColOp : Npu_Op<"host.im2col"> {
  let summary = "The im2col matrix of one image, built in DDR by the host";
  let description = [{
    `image` is [C, H, W], `kernel`, `strides` and `padding` are [h, w] (as for `forge.im2col`).
    The result is [OH*OW, C*KH*KW] with `result[oh*OW + ow, (c*KH + kh)*KW + kw] =
    image[c, oh*sh + kh - ph, ow*sw + kw - pw]`, zero outside the image. The source is a DDR
    matrix in one of two layouts: `layout = "nchw"`, [C*H, W], element (c, y, x) at row c*H + y,
    column x (an input image); or `"pixels"`, [H*W, C], element (c, y, x) at row y*W + x, column c
    (what the matmul of a previous convolution wrote).
  }];
  let arguments = (ins AnyMemRef:$source, AnyMemRef:$result, DenseI64ArrayAttr:$image,
                       DenseI64ArrayAttr:$kernel, DenseI64ArrayAttr:$strides,
                       DenseI64ArrayAttr:$padding, StrAttr:$layout);
  let assemblyFormat = "$source `to` $result attr-dict `:` type($source) `to` type($result)";
  let hasVerifier = 1;
}

def Npu_HostToNchwOp : Npu_Op<"host.to_nchw"> {
  let summary = "The [H*W, C] result of a convolution as an NCHW image, on the host";
  let description = [{
    `image` is [C, H, W]. The source is [H*W, C] (pixels as rows) and the result [C*H, W]
    (element (c, y, x) at row c*H + y, column x), the layout of an NCHW tensor of one image.
  }];
  let arguments = (ins AnyMemRef:$source, AnyMemRef:$result, DenseI64ArrayAttr:$image);
  let assemblyFormat = "$source `to` $result attr-dict `:` type($source) `to` type($result)";
  let hasVerifier = 1;
}

#endif // NPU_OPS
