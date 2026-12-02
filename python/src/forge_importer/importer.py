"""Translates a supported PyTorch subset into forge-dialect MLIR text.

Supported subset: single-input models built from nn.Linear, nn.Conv2d and ReLU. Anything
else raises UnsupportedOpError rather than silently producing wrong IR.

Weights are real. A constant whose elements are all equal is written as a splat
(`dense<0.0>`), a small one is written out, and a large one becomes
`dense_resource<name>` with its bytes in a trailer at the end of the text.
"""

import struct
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.export import ExportedProgram, export

from . import log


class UnsupportedOpError(NotImplementedError):
    """Raised when the exported graph uses an op outside the supported subset."""


# Constants with more elements than this are not written out in the IR text. They become
# `dense_resource<name>` and their bytes go in a trailer at the end of the file.
INLINE_LIMIT = 16


@dataclass
class EmitContext:
    """Shared state threaded through the node walk."""

    value_names: dict[str, str] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)
    resources: dict[str, str] = field(default_factory=dict)  # name -> hex-encoded bytes
    _counter: int = 0

    def fresh_ssa(self) -> str:
        ssa = self._counter
        self._counter += 1
        return f"%{ssa}"


def placeholder_tensor(exported: ExportedProgram, name: str) -> torch.Tensor:
    """The value behind a parameter, buffer or constant placeholder."""
    signature = exported.graph_signature
    keys = {
        **signature.inputs_to_parameters,
        **signature.inputs_to_buffers,
        **signature.inputs_to_lifted_tensor_constants,
    }
    if name not in keys:
        raise UnsupportedOpError(f"placeholder {name!r} has no known value")
    return {**exported.constants, **exported.state_dict}[keys[name]]


def float_text(value: np.float32) -> str:
    """Shortest text that reads back as the same f32, always with a decimal point."""
    text = str(value)
    return text.replace("e", ".0e") if "e" in text and "." not in text else text


def nested_text(values: np.ndarray) -> str:
    if values.ndim == 0:
        return float_text(np.float32(values))
    return "[" + ", ".join(nested_text(v) for v in values) + "]"


def const_attr(name: str, value: torch.Tensor, ctx: EmitContext) -> str:
    """The attribute of a forge.const holding `value`: a splat, the values written out, or a
    resource. `value` must already be f32 (tensor_type rejects anything else)."""
    data = value.detach().cpu().contiguous().numpy()
    if data.size == 0:
        raise UnsupportedOpError(f"constant {name!r} is empty")
    if not np.isfinite(data).all():
        raise UnsupportedOpError(f"constant {name!r} has NaN or infinity")
    bits = data.view(np.uint32)  # compare bits, so 0.0 and -0.0 are not one value
    if (bits == bits.flat[0]).all():
        return f"dense<{float_text(data.flat[0])}>"
    if data.size <= INLINE_LIMIT:
        return f"dense<{nested_text(data)}>"
    # MLIR resource blob: a 4-byte little-endian alignment, then the raw little-endian data
    ctx.resources[name] = (
        "0x" + struct.pack("<I", 4).hex() + data.astype("<f4").tobytes().hex()
    )
    return f"dense_resource<{name}>"


def as_node(arg: object) -> torch.fx.Node:
    if not isinstance(arg, torch.fx.Node):
        raise UnsupportedOpError(f"expected a tensor operand, got {arg!r}")
    else:
        return arg


def node_type(node: torch.fx.Node) -> str:
    return tensor_type(node.meta["val"].shape, node.meta["val"].dtype)


def fn_type(operands: list[str], result: str) -> str:
    return f"({', '.join(operands)}) -> {result}"


def conv2d_line(
    result: str,
    operands: list[str],
    operand_types: list[str],
    result_type: str,
    stride: tuple[int, int],
    padding: tuple[int, int],
) -> str:
    """One forge.conv2d line, shared by both front ends. `operands` is the input, the weight
    and, if there is one, the bias. Attributes are in the order MLIR prints them."""
    attrs = (
        f"{{padding = array<i64: {padding[0]}, {padding[1]}>, "
        f"strides = array<i64: {stride[0]}, {stride[1]}>}}"
    )
    signature = fn_type(operand_types, result_type)
    return f"{result} = forge.conv2d {', '.join(operands)} {attrs} : {signature}"


def int_pair(value: object, what: str) -> tuple[int, int]:
    """A stride, padding or dilation argument: a list or tuple of exactly two ints."""
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, int) for v in value)
    ):
        return value[0], value[1]
    raise UnsupportedOpError(f"conv2d {what} must be two ints, got {value!r}")


def emit_conv2d(node: torch.fx.Node, ctx: EmitContext) -> None:
    # aten.conv2d(input, weight, bias=None, stride=[1,1], padding=[0,0], dilation=[1,1], groups=1);
    # torch.export leaves trailing defaults out.
    args = list(node.args) + [None, [1, 1], [0, 0], [1, 1], 1][len(node.args) - 2 :]
    x, w = as_node(args[0]), as_node(args[1])
    stride = int_pair(args[3], "stride")
    padding = int_pair(args[4], "padding")
    if int_pair(args[5], "dilation") != (1, 1):
        raise UnsupportedOpError("conv2d with dilation is not supported")
    if args[6] != 1:
        raise UnsupportedOpError("conv2d with groups is not supported")

    operands = [x, w] + ([as_node(args[2])] if args[2] is not None else [])
    ssa_conv = ctx.fresh_ssa()
    ctx.lines.append(
        conv2d_line(
            ssa_conv,
            [ctx.value_names[n.name] for n in operands],
            [node_type(n) for n in operands],
            node_type(node),
            stride,
            padding,
        )
    )
    ctx.value_names[node.name] = ssa_conv


def emit_matmul(node: torch.fx.Node, ctx: EmitContext) -> None:
    lhs_node = as_node(node.args[0])
    rhs_node = as_node(node.args[1])

    ssa_matmul = ctx.fresh_ssa()
    signature = fn_type([node_type(lhs_node), node_type(rhs_node)], node_type(node))
    ctx.lines.append(
        f"{ssa_matmul} = forge.matmul {ctx.value_names[lhs_node.name]}, {ctx.value_names[rhs_node.name]} : {signature}"
    )

    ctx.value_names[node.name] = ssa_matmul


def emit_add(node: torch.fx.Node, ctx: EmitContext) -> None:
    lhs_node = as_node(node.args[0])
    rhs_node = as_node(node.args[1])

    ssa_add = ctx.fresh_ssa()
    signature = fn_type([node_type(lhs_node), node_type(rhs_node)], node_type(node))
    ctx.lines.append(
        f"{ssa_add} = forge.add {ctx.value_names[lhs_node.name]}, {ctx.value_names[rhs_node.name]} : {signature}"
    )

    ctx.value_names[node.name] = ssa_add


def emit_linear(node: torch.fx.Node, ctx: EmitContext) -> None:
    args = node.args
    with_bias = len(args) > 2

    lhs_node = as_node(args[0])
    rhs_node = as_node(args[1])
    type_result = node_type(node)

    ### Transpose Op
    transpose_rhs_node = torch.transpose(rhs_node.meta["val"], 0, 1)
    type_rhs_transpose = tensor_type(
        transpose_rhs_node.shape, rhs_node.meta["val"].dtype
    )
    ssa_transpose = ctx.fresh_ssa()
    signature = fn_type([node_type(rhs_node)], type_rhs_transpose)
    ctx.lines.append(
        f"{ssa_transpose} = forge.transpose {ctx.value_names[rhs_node.name]} : {signature}"
    )

    ### Matmul Op
    ssa_matmul = ctx.fresh_ssa()
    signature = fn_type([node_type(lhs_node), type_rhs_transpose], type_result)
    ctx.lines.append(
        f"{ssa_matmul} = forge.matmul {ctx.value_names[lhs_node.name]}, {ssa_transpose} : {signature}"
    )

    if with_bias:
        ### Add Op
        bias_node = as_node(args[2])
        ssa_add = ctx.fresh_ssa()
        signature = fn_type([type_result, node_type(bias_node)], type_result)
        ctx.lines.append(
            f"{ssa_add} = forge.add {ssa_matmul}, {ctx.value_names[bias_node.name]} : {signature}"
        )

        ctx.value_names[node.name] = ssa_add
    else:
        ctx.value_names[node.name] = ssa_matmul


def emit_relu(node: torch.fx.Node, ctx: EmitContext) -> None:
    ssa_relu = ctx.fresh_ssa()
    ctx.lines.append(
        f"{ssa_relu} = forge.relu {ctx.value_names[as_node(node.args[0]).name]} : {node_type(node)}"
    )

    ctx.value_names[node.name] = ssa_relu


DISPATCH_TABLE = {
    torch.ops.aten.mm.default: emit_matmul,
    torch.ops.aten.add.Tensor: emit_add,
    torch.ops.aten.relu.default: emit_relu,
    torch.ops.aten.linear.default: emit_linear,
    torch.ops.aten.conv2d.default: emit_conv2d,
}

DTYPE_MAP = {torch.float32: "f32"}


def tensor_type(shape: torch.Size, dtype: torch.dtype) -> str:
    dtype_str = DTYPE_MAP.get(dtype)
    if dtype_str is None:
        raise UnsupportedOpError(f"unsupported dtype: {dtype}")
    dims = "x".join(str(d) for d in shape)
    return f"tensor<{dims}x{dtype_str}>"


def render_function(
    ctx: EmitContext,
    input_type: str,
    output_names: list[str],
    output_types: list[str],
) -> str:
    """The finished text: `func.func @main` around ctx.lines, then the resource trailer."""
    types = ", ".join(output_types)
    ctx.lines.append(f"return {', '.join(output_names)} : {types}")
    header_output = f"({types})" if len(output_types) > 1 else types
    body = "\n".join(f"  {line}" for line in ctx.lines)
    text = f"func.func @main(%arg0: {input_type}) -> {header_output} {{\n{body}\n}}\n"
    if ctx.resources:
        entries = ",\n".join(f'      {k}: "{v}"' for k, v in ctx.resources.items())
        text += (
            "\n{-#\n  dialect_resources: {\n    builtin: {\n"
            f"{entries}\n    }}\n  }}\n#-}}\n"
        )
    return text


def import_module(model: torch.nn.Module, example_input: torch.Tensor) -> str:
    """Traces `model` and returns it as forge-dialect MLIR text."""
    exported = export(model, (example_input,))
    ctx = EmitContext()

    for node in exported.graph.nodes:
        if node.op == "placeholder":
            if str(node) in exported.graph_signature.user_inputs:
                ctx.value_names[node.name] = "%arg0"
                input_nodes_type = tensor_type(
                    node.meta["val"].shape, node.meta["val"].dtype
                )
                continue

            ssa = ctx.fresh_ssa()
            type_str = tensor_type(node.meta["val"].shape, node.meta["val"].dtype)
            attr = const_attr(node.name, placeholder_tensor(exported, node.name), ctx)
            ctx.lines.append(f"{ssa} = forge.const {attr} : {type_str}")
            ctx.value_names[node.name] = f"{ssa}"

        elif node.op == "call_function":
            if node.target not in DISPATCH_TABLE:
                log.get("importer").error(
                    "unsupported op %s (node %s); supported: %d ops",
                    node.target,
                    node.name,
                    len(DISPATCH_TABLE),
                )
                raise UnsupportedOpError(node.target)
            log.get("importer").debug("emit %s as %s", node.target, node.name)

            emit_func = DISPATCH_TABLE[node.target]
            emit_func(node, ctx)

        elif node.op == "output":
            output_nodes = node.args[0]

    output_types = []
    for out_node in output_nodes:
        if isinstance(out_node, torch.fx.Node):
            output_types.append(
                tensor_type(out_node.meta["val"].shape, out_node.meta["val"].dtype)
            )
        else:
            raise UnsupportedOpError(f"non-tensor output: {out_node!r}")

    text = render_function(
        ctx,
        input_nodes_type,
        [ctx.value_names[o.name] for o in output_nodes],
        output_types,
    )
    log.get("importer").info(
        "imported %s lines=%d outputs=%d",
        type(model).__name__,
        len(ctx.lines),
        len(output_types),
    )
    return text
