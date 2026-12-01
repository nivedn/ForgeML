"""Translates a supported ONNX subset into forge-dialect MLIR text.

It gives the same text as the PyTorch importer for the same model: MatMul, Add, Relu,
Transpose and Gemm (with `transB`, no scaling) are supported, initializers become real
weights, and anything else raises UnsupportedOpError rather than guessing.
"""

import os
import re
from collections.abc import Callable
from typing import Any

import onnx
import torch
from onnx import TensorProto, ValueInfoProto, helper, numpy_helper, shape_inference

from .importer import (
    EmitContext,
    UnsupportedOpError,
    const_attr,
    fn_type,
    render_function,
    tensor_type,
)

# Earlier opsets give Add and Gemm other meanings (explicit broadcast attributes).
MIN_OPSET = 11


def dims_of(value: ValueInfoProto) -> list[int]:
    """The static shape of a tensor value; anything else is an error."""
    if not value.type.HasField("tensor_type"):
        raise UnsupportedOpError(f"{value.name!r} is not a tensor")
    tensor = value.type.tensor_type
    if tensor.elem_type != TensorProto.FLOAT:
        raise UnsupportedOpError(
            f"unsupported dtype of {value.name!r}: {tensor.elem_type}"
        )
    if not tensor.HasField("shape") or len(tensor.shape.dim) == 0:
        raise UnsupportedOpError(f"{value.name!r} has no shape or is a scalar")
    if not all(d.HasField("dim_value") for d in tensor.shape.dim):
        raise UnsupportedOpError(
            f"{value.name!r} has a dynamic dimension; static shapes only"
        )
    return [d.dim_value for d in tensor.shape.dim]


def type_text(dims: list[int]) -> str:
    return tensor_type(torch.Size(dims), torch.float32)


def resource_key(name: str, ctx: EmitContext) -> str:
    """ONNX names like 'fc1.weight' are not valid MLIR resource names, and two names can
    collapse to the same one, so make each key a plain identifier and unique."""
    key = re.sub(r"\W", "_", name)
    if key[0].isdigit():
        key = "_" + key
    unique, n = key, 1
    while unique in ctx.resources:
        unique, n = f"{key}_{n}", n + 1
    return unique


def import_onnx(model: onnx.ModelProto | str | os.PathLike[str]) -> str:
    """Reads an ONNX model (or the path of one) and returns it as forge-dialect MLIR text."""
    if not isinstance(model, onnx.ModelProto):
        model = onnx.load(model)
    onnx.checker.check_model(model)
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx") and opset.version < MIN_OPSET:
            raise UnsupportedOpError(f"opset {opset.version} is older than {MIN_OPSET}")
    model = shape_inference.infer_shapes(model)
    graph = model.graph

    initializers = {i.name: i for i in graph.initializer}
    values = {v.name: v for v in [*graph.value_info, *graph.output, *graph.input]}
    inputs = [i for i in graph.input if i.name not in initializers]
    if len(inputs) != 1:
        raise UnsupportedOpError(f"expected exactly one graph input, got {len(inputs)}")

    ctx = EmitContext()
    ssa: dict[str, str] = {inputs[0].name: "%arg0"}
    dims: dict[str, list[int]] = {inputs[0].name: dims_of(inputs[0])}
    input_type = type_text(dims[inputs[0].name])

    for init in graph.initializer:  # weights first, as the PyTorch importer does
        if init.data_type != TensorProto.FLOAT:
            raise UnsupportedOpError(
                f"unsupported dtype of {init.name!r}: {init.data_type}"
            )
        if len(init.dims) == 0:
            raise UnsupportedOpError(f"{init.name!r} is a scalar")
        weight = torch.from_numpy(numpy_helper.to_array(init).copy())
        attr = const_attr(resource_key(init.name, ctx), weight, ctx)
        ssa[init.name] = ctx.fresh_ssa()
        dims[init.name] = list(init.dims)
        ctx.lines.append(
            f"{ssa[init.name]} = forge.const {attr} : {type_text(dims[init.name])}"
        )

    for node in graph.node:
        if node.domain not in ("", "ai.onnx"):
            raise UnsupportedOpError(f"onnx op {node.domain}.{node.op_type}")
        if node.op_type not in EMITTERS:
            raise UnsupportedOpError(f"onnx op {node.op_type}")
        for name in node.input:
            if name and name not in ssa:
                raise UnsupportedOpError(f"{name!r} is used before it is defined")
        out = node.output[0]
        if out not in values:
            raise UnsupportedOpError(f"cannot infer the shape of {out!r}")
        dims[out] = dims_of(values[out])
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        ssa[out] = EMITTERS[node.op_type](node, attrs, ctx, ssa, dims)

    for out in graph.output:
        if out.name not in ssa:
            raise UnsupportedOpError(f"output {out.name!r} is never defined")
    return render_function(
        ctx,
        input_type,
        [ssa[o.name] for o in graph.output],
        [type_text(dims_of(o)) for o in graph.output],
    )


# Emitters. Each appends the lines of one node and returns the SSA name of its result.
# `dims[node.output[0]]` is already set; `ssa` maps ONNX names to SSA names for operands.


def emit_matmul(node: Any, attrs: dict, ctx: EmitContext, ssa: dict, dims: dict) -> str:
    a, b = node.input
    if len(dims[a]) < 2 or len(dims[b]) != 2:
        raise UnsupportedOpError("onnx op MatMul needs a right-hand side of rank 2")
    signature = fn_type(
        [type_text(dims[a]), type_text(dims[b])], type_text(dims[node.output[0]])
    )
    result = ctx.fresh_ssa()
    ctx.lines.append(f"{result} = forge.matmul {ssa[a]}, {ssa[b]} : {signature}")
    return result


def emit_add(node: Any, attrs: dict, ctx: EmitContext, ssa: dict, dims: dict) -> str:
    a, b = node.input
    signature = fn_type(
        [type_text(dims[a]), type_text(dims[b])], type_text(dims[node.output[0]])
    )
    result = ctx.fresh_ssa()
    ctx.lines.append(f"{result} = forge.add {ssa[a]}, {ssa[b]} : {signature}")
    return result


def emit_relu(node: Any, attrs: dict, ctx: EmitContext, ssa: dict, dims: dict) -> str:
    (a,) = node.input
    result = ctx.fresh_ssa()
    ctx.lines.append(
        f"{result} = forge.relu {ssa[a]} : {type_text(dims[node.output[0]])}"
    )
    return result


def emit_transpose(
    node: Any, attrs: dict, ctx: EmitContext, ssa: dict, dims: dict
) -> str:
    (a,) = node.input
    if len(dims[a]) != 2 or list(attrs.get("perm", [1, 0])) != [1, 0]:
        raise UnsupportedOpError(
            "onnx op Transpose is only supported as a 2-D transpose"
        )
    signature = fn_type([type_text(dims[a])], type_text(dims[node.output[0]]))
    result = ctx.fresh_ssa()
    ctx.lines.append(f"{result} = forge.transpose {ssa[a]} : {signature}")
    return result


def emit_gemm(node: Any, attrs: dict, ctx: EmitContext, ssa: dict, dims: dict) -> str:
    a, b = node.input[0], node.input[1]
    c = node.input[2] if len(node.input) > 2 and node.input[2] else None
    if attrs.get("transA", 0) or attrs.get("alpha", 1.0) != 1.0:
        raise UnsupportedOpError(
            "onnx op Gemm is only supported with transA=0 and alpha=1"
        )
    if c is not None and attrs.get("beta", 1.0) != 1.0:
        raise UnsupportedOpError("onnx op Gemm is only supported with beta=1")
    if len(dims[a]) != 2 or len(dims[b]) != 2:
        raise UnsupportedOpError("onnx op Gemm needs rank-2 operands")

    weight, weight_dims = ssa[b], dims[b]
    if attrs.get("transB", 0):  # the usual linear layer: W is [out, in]
        weight_dims = dims[b][::-1]
        signature = fn_type([type_text(dims[b])], type_text(weight_dims))
        weight = ctx.fresh_ssa()
        ctx.lines.append(f"{weight} = forge.transpose {ssa[b]} : {signature}")
    result_type = type_text(dims[node.output[0]])
    signature = fn_type([type_text(dims[a]), type_text(weight_dims)], result_type)
    result = ctx.fresh_ssa()
    ctx.lines.append(f"{result} = forge.matmul {ssa[a]}, {weight} : {signature}")
    if c is not None:
        signature = fn_type([result_type, type_text(dims[c])], result_type)
        summed = ctx.fresh_ssa()
        ctx.lines.append(f"{summed} = forge.add {result}, {ssa[c]} : {signature}")
        result = summed
    return result


EMITTERS: dict[str, Callable[..., str]] = {
    "MatMul": emit_matmul,
    "Add": emit_add,
    "Relu": emit_relu,
    "Transpose": emit_transpose,
    "Gemm": emit_gemm,
}
